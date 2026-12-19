# Nimbus Cloud Incident Response Runbook (fictional)

Incidents are classified by severity. SEV1 means a full customer-facing outage or data loss risk. SEV2 means a major feature is degraded for many customers. SEV3 is a minor issue with a workaround.

For a SEV1, the on-call engineer must acknowledge the page within five minutes and declare an incident commander within fifteen minutes. A status page update must be published within 30 minutes of declaring a SEV1, and then every hour until resolution.

The incident commander coordinates the response but should not personally debug the system. A separate communications lead handles updates to customers and to internal leadership.

After every SEV1 or SEV2, the team writes a blameless postmortem. The postmortem draft is due within five working days and must list the timeline, the root cause, the impact in customer minutes, and action items with named owners.

Rollbacks are the preferred first response when an incident starts within two hours of a deployment. Engineers do not need approval to roll back; they only need to announce it in the incident channel.

On-call engineers receive a weekly allowance of Rs 4,000 for being on call, plus Rs 1,500 for every night they are paged between midnight and 6 a.m.