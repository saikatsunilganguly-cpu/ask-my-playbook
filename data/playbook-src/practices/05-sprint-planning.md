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
- **Moves the Product Goal forward:** the team can say how this Sprint gets the product closer to it.

## Capacity, honestly

**My practice:** plan to ~70–80% of theoretical capacity. The Scrum Guide gives no percentage, so treat it as a starting point. Account for support/BAU load, Scrum events, absences and unplanned work, using the team's *own* history, not hope.

## Forecasting

Use throughput ranges (for example, "we finish 8–12 items 85% of the time") rather than single-number velocity.

## Make uncertainty visible

Identify assumptions, technical risks and external dependencies rather than hiding them behind confident estimates.

## Anti-patterns I coach out

| Anti-pattern | Response |
|---|---|
| PO assigns tasks to people | Team self-selects; PO owns *what*, team owns *how* |
| Commitment = 120% of last sprint | Show the team's own completion history |
| No Sprint Goal | Keep planning until there is one. Scrum rule: the Sprint Goal must be final before Sprint Planning ends |
| Planning a two-week Sprint takes 4 hours | Better refinement beforehand. This is my own view: the Scrum Guide allows up to 8 hours for a one-month Sprint, and usually less for shorter ones |

## What I watch out for

Overcommitment, planning by velocity alone, unclear goals, and managers assigning work to individuals.

## How I know it's working

Developers understand the goal, can explain their forecast, and have enough clarity to begin collaborating. I don't equate a successful Sprint with completing every ticket originally selected: the Sprint Goal gives direction while allowing flexibility as the team learns.

## Foundation

The capacity check, pre-mortem and Fist of Five are optional practices I add. The Scrum Guide defines Sprint Planning around why the Sprint is valuable, what can be Done, and how the work will be accomplished.

Template: [sprint-planning-agenda.md](../templates/sprint-planning-agenda.md)
