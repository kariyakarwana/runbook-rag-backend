# Incident Response Guide

This document describes the fictional Runbook Demo service.

## Initial response

Record the incident start time, affected service, symptoms, and recent changes.
Assign one incident owner to coordinate the response.

## Errors after a deployment

Compare the start of the errors with the latest deployment time.
Inspect service health, application logs, and dependency connectivity.

If evidence points to the new release, follow the Deployment Runbook.
The incident owner must approve a production rollback.

## Communication

During an active high-severity incident, publish an internal status update
every 15 minutes.

Each update should describe the impact, current investigation, and next action.

## Incident closure

Confirm that the service has recovered before closing the incident.
Document the root cause, recovery actions, and follow-up tasks.