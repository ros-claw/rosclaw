# Explicit Native model selection

Use an exact provider and model pair to choose the starting model of a chat.

```text
rosclaw chat --provider <provider> --model <model>
rosclaw chat --continue --provider <provider> --model <model>
rosclaw continue --provider <provider> --model <model>
rosclaw resume <session> --provider <provider> --model <model>
```

The pair is checked against Pi's local model and credential configuration before
the launcher starts the mission service. Selection leaves global defaults and
credential files intact. It establishes local configuration availability.
The provider can still reject a later request.

Explicit resume and continuation create a private transcript with a fresh
session ID and simulation mission. Native shows the original and new session
IDs and the selected model at startup. The fork keeps the selected ancestry,
records the source path, and excludes extension custom records and discarded
branches. The source transcript and its recorded model remain available to
ordinary resume. A live or stale writer blocks the fork. A recorded thinking
level that the target model cannot support also stops the fork.

Choose a source whose conversation can be shared with the target provider
before sending a new prompt. Existing assistant tool calls are historical
records. If a compaction boundary depends on a removed record, Native refuses
the fork because it cannot verify the retained context.
