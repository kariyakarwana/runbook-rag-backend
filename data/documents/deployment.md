# Deployment Runbook

This document describes the fictional Runbook Demo service.

## Deployment requirements

Production deployment requires a reviewed pull request merged into main.
The continuous integration pipeline must pass linting, unit tests, and the
container build before deployment begins.

## Deployment procedure

Deploy the container image tagged with the approved Git commit SHA.
Wait for the new instance to become ready before sending traffic to it.
Check the /health endpoint and perform a test login after deployment.

## Rollback procedure

If the new release fails its health checks, restore the previous healthy
container image and verify the service again.

Do not automatically reverse database migrations during a rollback.
The deployment owner must check migration compatibility first.