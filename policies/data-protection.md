# Data protection for local AI services (template)

## Purpose

This policy sets out how personal and confidential data may be processed with
AI services that run on the institution's own infrastructure. It applies the
principles of the GDPR (Art. 5) to the specific risks of language models.

## Scope

All models served from the cluster, all users of these services and all logs
they produce.

## Rules

1. **Lawful basis and purpose.** Personal data may only be entered when there is
   a lawful basis for the purpose (Art. 6) and, for special categories such as
   health data, an exception under Art. 9. The service owner documents the
   processing in the record of processing activities (Art. 30).
2. **Data minimisation.** Users enter only the data needed for the task and
   remove names and identifiers where the task allows it.
3. **Data classification.** Each model in `configs/models.yaml` has a highest
   allowed data class. Data above that class must not be entered.
4. **No transfer to third parties.** Models run on premises. Weights are loaded
   from a local cache, run-time downloads and telemetry are disabled, and no
   prompt leaves the cluster.
5. **Logging.** Prompts and outputs are not stored by the service. Logs contain
   only timing, token counts, user account and job id, and are deleted after a
   fixed retention period.
6. **Security of processing (Art. 32).** Access only with personal accounts,
   encrypted transport, servers bound to localhost or behind an authenticating
   proxy, regular patching.
7. **Data protection by design (Art. 25).** New services are reviewed before go
   live. A data protection impact assessment (Art. 35) is carried out when the
   processing is likely to result in a high risk, for example large-scale
   processing of special categories of data.
8. **Rights of data subjects.** Because prompts are not stored, requests for
   access or erasure concern only the account and usage logs.

## Responsibilities

* Service owner: keeps the model catalogue, logs and documentation up to date.
* Users: classify their data and follow these rules.
* Data protection officer: advises and reviews new services.
