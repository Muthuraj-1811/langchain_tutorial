# Acme Corp Engineering Handbook (Sample Knowledge Base)

## Remote Work Policy
Employees may work remotely up to 3 days per week (Tuesday, Wednesday, and Thursday are flexible; Monday and Friday are core in-office collaboration days). Full-time remote work requires written approval from both the Engineering Manager and VP of Engineering.

## Expense Reimbursement
Standard work equipment such as keyboards, mice, and laptop stands up to $200 per year can be expensed without pre-approval. Any purchase above $200 requires manager approval before buying. Receipts must be submitted in Expensify within 30 days of purchase.

## On-Call Rotation & Incident Response
Backend engineers participate in a weekly on-call rotation starting Mondays at 9:00 AM. Engineers receive a $500 weekly stipend for being on call. For SEV-1 production outages, acknowledge the page within 15 minutes and post an initial status update in #incidents within 30 minutes.

## Paid Time Off (PTO)
Full-time employees receive 20 days of PTO per year, accrued monthly. Up to 5 unused PTO days can be carried over into the next calendar year. Requests for more than 5 consecutive business days should be submitted at least 2 weeks in advance.

## Code Review & Deployment Guidelines
Every pull request requires at least 1 approving review from a code owner before merging to `main`. All CI checks (lint, unit tests, and build) must pass. Production deployments happen automatically after merge on weekdays between 10:00 AM and 4:00 PM; Friday afternoon deploys after 2:00 PM are frozen unless it is a critical hotfix.
