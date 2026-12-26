# Homelab fork

Branch `homelab` (the default branch) = an upstream release of
[jekalmin/extended_openai_conversation](https://github.com/jekalmin/extended_openai_conversation)
plus the changes below. Echo Experience needs them: its `echo_*` tools reach the
model through Home Assistant's LLM API.

## Homelab releases

For every deployment, test the changes, update the manifest version and push
the tested commit to GitHub. Publish a GitHub release with a v-prefixed version
tag on that commit. Refresh Home Assistant Marketplace and install the exact
release through Marketplace. Verify the installed version, check configuration
and restart Core while idle. Check Repairs and the Echo Home voice path.
Keep upstream tags separate from the fork's release tags.

## Carried changes

Echo Home passes explicit lighting holds from registered Echo devices to
Echo Experience 0.19.0 before model processing. The integration validates the
room and returns a spoken confirmation or error. These requests use the normal
chat log and bypass the Brief Mode chime. The hook is inactive without a
configured lighting_holds map.

1. **Upstream PR [#446](https://github.com/jekalmin/extended_openai_conversation/pull/446)**
   (simcop2387, branch `feature/hass-llm-api-integrations`) — built-in HA LLM API tool access.
   Not merged upstream yet. Merged here at `2148ba8`.
2. **PR #446 on HA 2026.10** — its `llm_api` tool path unwraps `llm.ToolResult` and builds the
   result with `_make_tool_result_content`.
3. **Unconvertible tool schemas (HA 2026.9+)** — use probatio's converter when present; schema
   helpers skip non-dict fragments; a tool whose parameters can't be converted gets an empty
   schema instead of breaking every request.

4. **Voice turns always end in something sayable** (2026-11-13). The turn has a `TURN_TIMEOUT`
   (10 s, `const.py`); a timeout, `TokenLengthExceededError` or `ParseArgumentsFailed` answers
   `FALLBACK_SPEECH` ("Sorry, I got stuck on that…"), an `OpenAIError` and any other
   `HomeAssistantError` a short apology. The exception text goes to the log, not the speaker
   (upstream speaks "Something went wrong: token length(`2048`) exceeded…"). A length stop logs how
   much hidden reasoning (`reasoning_content`, vLLM reasoning parsers) and text it produced.
   A turn that ends with no text is not silent either: after a failed tool call it says
   `FALLBACK_SPEECH`, after a successful one "OK." (2026-11-13: a model retried a rejected tool call
   to the function-call limit and the Echo said nothing).

5. **Quiet CI** (2026-11-13). GitHub paused this fork's workflows on 2026-10-23 ("due to the scale
   of GitHub Actions usage"); `ci` and `hacs` had run nightly, and `ci` failed every night on HA dev.
   No nightly schedules now; `hacs` runs on `homelab` pushes, PRs and by hand; Type Check and
   Test (HA dev) are advisory (`continue-on-error`). Re-enable paused workflows on the repo's
   Actions tab ("A repository maintainer can choose to re-enable these"); there is no API for it.

6. **Tool instructions reach the model** (2026-11-30). PR #446 hands the model the tools of the
   selected Home Assistant LLM APIs but not the instructions each API supplies with them
   (`APIInstance.api_prompt`). Tools for Assist's "General knowledge questions should be deferred
   to the web search tool" therefore never arrived, and the Echo declined everyday questions
   ("how long do you boil an egg") instead of searching. New advanced option **Pass tool
   instructions to the model** (`include_api_prompt`, off by default) appends the API prompt to
   the agent's system prompt, as Home Assistant's own agents do. Off by default because the
   built-in Assist API's instructions repeat the exposed entity list.

7. **One request at the function-call limit, and it asks for an answer** (2026-11-30). Once
   `max_function_calls_per_conversation` is reached the request goes out with `tool_choice: none`.
   A model that wanted one more tool call then returned an empty message, the loop saw unanswered
   tool results and re-sent the identical request until `MAX_TOOL_ITERATIONS`: 18 repeats and
   4.5 s before the Echo said "OK." to "what temperature should I cook beef burgers". The request
   at the limit now ends with `LIMIT_NUDGE` as a user message ("Do not call any more tools. Answer
   now ... from the results above") and is made once.

8. **Tool names match with `-` and `_` treated alike** (2026-12-08). A tool call is looked up by
   its exact name first, then as the one tool whose name differs only in hyphens against
   underscores, and runs under the tool's own name. vLLM 0.34's Gemma 4 parser returns
   `basic-utilities__calculate` as `basic_utilities__calculate` (22 of 333 benchmark requests), and
   Home Assistant prefixes a tool name with a hyphenated API slug when two selected APIs share
   it; such a call used to end in `FunctionNotFound` and "Sorry, something went wrong". Two
   tools that differ only that way are left unmatched.

9. **Echo Brief Mode** (2026-12-14). For registered Echo Experience devices on
   `conversation.echo_home`, accepted light, TV and plug controls can finish
   before the follow-up model call. The Show receives a readable caption. A
   typed string selects local audio through Assist's existing media override,
   including on ESPHome Dots. The sound means the request was accepted.
   Questions, retries, mixed results and streamed replies keep normal speech.

   In Developer Tools → Actions, run
   `extended_openai_conversation.set_brief_mode` with `enabled: true` and optional
   `volume: normal` (also quiet or loud). Settings persist. Use `enabled: false`
   to restore speech. New installations default to off. Deploy brief.py and
   the three brief_*.mp3 files alongside the fork. No satellite changes required.
   Core 2026.12 exposes no per-agent audio override, so brief.py wraps the
   private default processor's text_to_speech method in memory. Check that
   method and the tts-start acknowledge_override flag after Core upgrades.
   An incompatible signature leaves speech enabled.

10. **"Something went wrong." instead of "The action failed."** (2026-12-25). A reply that opens
   with "The action failed." is reworded as it streams, for the voice and the screen alike; any
   words after it stay. Done here and not in the prompt because each prompt wording tried either
   sent more volume requests to the wrong tool or made the model retry or claim success.

Guarded by `tests/test_reword_failure.py`, `tests/test_homelab_llm_api.py`, `tests/test_homelab_voice_fallback.py` and `tests/test_brief.py`.

## Staying current

`.github/workflows/upstream-sync.yml` runs weekly (Mon 06:17 UTC, or by hand):

- newest upstream release on the line `homelab` is built on (e.g. 3.x, ignoring 2.x patches) merges cleanly → branch `sync/<tag>`, a PR into `homelab`, CI dispatched on it;
- merge conflicts → an issue listing the files;
- PR #446 gets new commits or is merged → an issue.

Manual merge:

```bash
git fetch upstream --tags
git switch homelab && git merge <tag>
# resolve, keep the changes above, then:
git push origin homelab
```

Upstream `develop` is ahead of releases; we follow releases only.
