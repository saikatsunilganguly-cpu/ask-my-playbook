# Sprint Planning

## Goal first, tickets second

```mermaid
flowchart TD
    A[PO brings the objective + ordered backlog] --> B[Team drafts the Sprint Goal]
    B --> C[Capacity check: absences, meetings, support load]
    C --> D[Select items that serve the goal]
    D --> E[Plan the first days in detail]
    E --> F[Pre-mortem: top 3 risks]
    F --> G[Fist of Five confidence check]
```

## What makes a good Sprint Goal

- **Outcome, not output:** "Customers can update their payment method in self-service", not "Finish PAY-210 to 220".
- **One sentence** a stakeholder understands.
- **Allows trade-offs:** if something slips, the team knows what to protect.

## Capacity, honestly

Plan to ~70–80% of theoretical capacity. Account for support/BAU load, ceremonies, absences and unplanned work, using the team's *own* history, not hope.

## Forecasting

Use throughput ranges (e.g. "we finish 8–12 items 85% of the time") rather than single-number velocity. See [Agile-Metrics-Lab](https://github.com/saikatsunilganguly-cpu/Agile-Metrics-Lab).

## Anti-patterns I coach out

| Anti-pattern | Response |
|---|---|
| PO assigns tasks to people | Team self-selects; PO owns *what*, team owns *how* |
| Commitment = 120% of last sprint | Show the team's own completion history |
| No Sprint Goal | Don't start until there is one |
| Planning takes 4 hours | Better refinement beforehand |

Template: [sprint-planning-agenda.md](../templates/sprint-planning-agenda.md)
