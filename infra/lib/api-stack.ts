// The API: the backend container on Lambda, reachable through a streaming Function URL.
//
// Step 1 of milestone 9 (the spike): prove the SSE chat streams from AWS.
// Coming next: DynamoDB for sessions and chat memory (step 2), CloudFront in front
// with the Function URL locked to it (step 3).
import * as path from 'path';
import * as cdk from 'aws-cdk-lib';
import { Construct } from 'constructs';
import { Platform } from 'aws-cdk-lib/aws-ecr-assets';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as ssm from 'aws-cdk-lib/aws-ssm';

const GROQ_KEY_PARAMETER = '/foliowise/groq-api-key'; // created once by hand (SecureString)

export class ApiStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props?: cdk.StackProps) {
    super(scope, id, props);

    // CDK can't create SecureString parameters, so we reference the one made by hand.
    const groqKey = ssm.StringParameter.fromSecureStringParameterAttributes(this, 'GroqKey', {
      parameterName: GROQ_KEY_PARAMETER,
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
      },
    });
    groqKey.grantRead(api); // least privilege: only this one parameter

    // RESPONSE_STREAM: send bytes as the app writes them (our SSE chat), not all at once.
    // Public for the spike; locked to CloudFront in step 3.
    const url = api.addFunctionUrl({
      authType: lambda.FunctionUrlAuthType.NONE,
      invokeMode: lambda.InvokeMode.RESPONSE_STREAM,
    });

    new cdk.CfnOutput(this, 'ApiUrl', { value: url.url });
  }
}
