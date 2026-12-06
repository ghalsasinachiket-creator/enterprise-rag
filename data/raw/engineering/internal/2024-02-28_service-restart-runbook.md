---
title: Service Restart Runbook
department: engineering
classification: internal
date: 2024-02-28
---

# Service Restart Runbook

## Symptoms

The service stops responding to health checks and the dashboard shows rising error rates.

## Steps

Drain traffic from the affected node, restart the service unit, and wait for the health check to pass.

## Verification

Confirm the error rate returns to baseline within ten minutes and close the alert.
