# Authentication Troubleshooting

This document describes the fictional Runbook Demo service.

## HTTP 401 after deployment

An HTTP 401 response means the request did not provide acceptable
authentication credentials.

Check whether the access token has expired.
Verify that the token issuer and audience match the service configuration.
Confirm that the service has the correct token verification key.

Never copy access tokens, passwords, or signing keys into application logs.

## HTTP 403 responses

An HTTP 403 response means the authenticated account does not have
permission to perform the requested operation.

Check the account role and the permission required by the endpoint.

## Login service unavailable

If login requests return HTTP 503, check the authentication service health
and its database connectivity.

Escalate to the on-call engineer if the service remains unavailable.