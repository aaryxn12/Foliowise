#!/usr/bin/env node
// The CDK app: which stacks exist and where they deploy.
// Run from infra/:  npx cdk diff  |  npx cdk deploy  |  npx cdk destroy
import * as cdk from 'aws-cdk-lib';
import { ApiStack } from '../lib/api-stack';

const app = new cdk.App();

new ApiStack(app, 'FoliowiseApi', {
  env: { account: process.env.CDK_DEFAULT_ACCOUNT, region: 'ap-south-1' }, // Mumbai
});

// Every resource gets this tag, so FolioWise costs can be filtered in AWS Billing.
cdk.Tags.of(app).add('project', 'foliowise');
