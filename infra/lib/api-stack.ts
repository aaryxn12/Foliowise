// The API: the backend container on Lambda, reachable through a streaming Function URL.
//
// Step 1 (the spike): proved the SSE chat streams from AWS.
// Step 2: DynamoDB holds sessions, rate-limit counters and chat memory, so every
// Lambda copy shares them. Coming next: CloudFront in front, with the Function URL
// locked to it (step 3).
import * as path from 'path';
import * as cdk from 'aws-cdk-lib';
import { Construct } from 'constructs';
import * as dynamodb from 'aws-cdk-lib/aws-dynamodb';
import * as iam from 'aws-cdk-lib/aws-iam';
import { Platform } from 'aws-cdk-lib/aws-ecr-assets';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as ssm from 'aws-cdk-lib/aws-ssm';

const GROQ_KEY_PARAMETER = '/foliowise/groq-api-key'; // created once by hand (SecureString)

export class ApiStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    // CDK can't create SecureString parameters, so we reference the one made by hand.
    const groqKey = ssm.StringParameter.fromSecureStringParameterAttributes(this, 'GroqKey', {
      parameterName: GROQ_KEY_PARAMETER,
    });

    // Sessions and rate-limit counters: one item each, keyed "session#<id>" or
    // "rate#<endpoint>#<ip>#<window>". DynamoDB deletes items after `expires_at`.
    // On-demand billing: pay per request, nothing while idle.
    const appTable = new dynamodb.Table(this, 'AppTable', {
      partitionKey: { name: 'pk', type: dynamodb.AttributeType.STRING },
      billingMode: dynamodb.BillingMode.PAY_PER_REQUEST,
      timeToLiveAttribute: 'expires_at',
      removalPolicy: cdk.RemovalPolicy.DESTROY, // short-lived data; `cdk destroy` removes it
    });

    // Chat memory and plan history, in the layout langgraph-checkpoint-aws expects
    // (PK + SK, TTL attribute "ttl").
    const checkpointTable = new dynamodb.Table(this, 'CheckpointTable', {
      partitionKey: { name: 'PK', type: dynamodb.AttributeType.STRING },
      sortKey: { name: 'SK', type: dynamodb.AttributeType.STRING },
      billingMode: dynamodb.BillingMode.PAY_PER_REQUEST,
      timeToLiveAttribute: 'ttl',
      removalPolicy: cdk.RemovalPolicy.DESTROY,
    });

    // Checkpoints still over ~350 KB after compression go here (DynamoDB's item limit
    // is 400 KB). Private; the library sets its own 30-day expiry rule.
    const checkpointBucket = new s3.Bucket(this, 'CheckpointBucket', {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      enforceSSL: true,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
      autoDeleteObjects: true, // lets `cdk destroy` remove a non-empty bucket
    });

    const logGroup = new logs.LogGroup(this, 'ApiLogs', {
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: cdk.RemovalPolicy.DESTROY, // `cdk destroy` removes the logs too
    });

    // `cdk deploy` builds backend/Dockerfile on your Mac (arm64, like Lambda below)
    // and pushes it to the ECR repository that `cdk bootstrap` created.
    const api = new lambda.DockerImageFunction(this, 'ApiFunction', {
      code: lambda.DockerImageCode.fromImageAsset(path.join(__dirname, '..', '..', 'backend'), {
        platform: Platform.LINUX_ARM64,
      }),
      architecture: lambda.Architecture.ARM_64, // cheaper than x86, and matches the Mac build
      memorySize: 1024,
      timeout: cdk.Duration.seconds(60),
      logGroup,
      environment: {
        GROQ_API_KEY_PARAMETER: GROQ_KEY_PARAMETER, // the app reads the key at runtime
        LANGSMITH_TRACING: 'false', // traces would contain users' financial answers
        APP_TABLE: appTable.tableName,
        CHECKPOINT_TABLE: checkpointTable.tableName,
        CHECKPOINT_BUCKET: checkpointBucket.bucketName,
      },
    });
    // Least privilege: each grant covers only this one resource.
    groqKey.grantRead(api);
    appTable.grantReadWriteData(api);
    checkpointTable.grantReadWriteData(api);
    checkpointBucket.grantReadWrite(api);
    // The checkpointer sets the bucket's expiry rule itself when it starts.
    api.addToRolePolicy(
      new iam.PolicyStatement({
        actions: ['s3:GetLifecycleConfiguration', 's3:PutLifecycleConfiguration'],
        resources: [checkpointBucket.bucketArn],
      }),
    );

    // RESPONSE_STREAM: send bytes as the app writes them (our SSE chat), not all at once.
    // Public for the spike; locked to CloudFront in step 3.
    const url = api.addFunctionUrl({
      authType: lambda.FunctionUrlAuthType.NONE,
      invokeMode: lambda.InvokeMode.RESPONSE_STREAM,
    });

    new cdk.CfnOutput(this, 'ApiUrl', { value: url.url });
  }
}
