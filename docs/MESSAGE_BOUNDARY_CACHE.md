# Reuse long chat history when the last user message is edited

## Why this helps

An agent can keep the same long history but replace the final user message.
The final cached state no longer matches, and the nearest periodic checkpoint
may be far behind. The engine then rereads history it already processed.

This opt-in change saves one checkpoint at the previous turn boundary, before
the final message. Normal token and image-prefix validation stays in charge of
reuse.

## Use and limits

Set `STRATA_CACHE_MESSAGE_BOUNDARY=1` before starting the engine.
It is off by default, requires prompt caching and a valid turn token, and
takes a last message of at most 16,384 tokens. The prefix has no smallest size
when the request continues the live conversation; otherwise it needs 8,192 tokens.
Layer-split execution is excluded (`multi_gpu`); helper-expert GPUs still work.

What it costs a request: one more copy of the running state, and one more part
to read. With one new message in a live conversation that part is a few tokens;
several new messages, or a fresh prompt, split a batched read.

**A slot of its own.** One message checkpoint is kept at a time, beside the
`--prompt-cache` count, so it takes the RAM of one more checkpoint (also in every
parked conversation). The ordinary checkpoints kept are the same as without it.
Before, it was marked as the tail checkpoint: once the cache was full, the turn
checkpoint saved later in the same request replaced it, and the switch had no
effect on a long conversation. The Intel (SYCL) engine still works the old way,
with 8,192 tokens as the smallest prefix.

## Clients that rewrite their history: `STRATA_CACHE_LEARNED_CUT=1`

Some clients change what they already sent: a block of details that moves along
with the last message, or old tool results that are shortened after a few turns.
The prompt then differs from the one before in front of the last turn checkpoint,
and the engine resumes far back. These clients tend to do it in the same place
each time.

With this switch the engine compares each prompt with the previous one of the same
conversation. After two rewrites at about the same distance from the end (counted
in turns) it saves one more checkpoint in front of that place, so the next rewrite
resumes there. For a client that only appends it does nothing. A checkpoint that
turned out useless doubles the number of rewrites it waits for, and four prompts
without a rewrite stop it. It remembers the last prompt of eight conversations.
Off by default; one GPU only (no `--layer-split`), not in the Intel (SYCL) engine.

A cut costs one more part to read and one copy of the running state. The newest
learned checkpoint is kept beside the `--prompt-cache` count; older ones use only
the room it has left. Splitting the read can change floating-point results, as the
other checkpoint cuts do. If a message checkpoint, the system prompt's or a pinned
one falls on the same place, no second one is saved.

**Simulated, not measured on a GPU:** 20 synthetic conversations of 60 requests per
pattern, replayed through the engine's checkpoint rules. Tokens read again per request
(tokens that were in the prompt before and were read once more):

| Client | Neither | Message boundary | Learned cut | Both |
| --- | ---: | ---: | ---: | ---: |
| Only appends | 0 | 0 | 0 | 0 |
| Edits the last message in 25% of the requests | 270 | 4 | 239 | 4 |
| Goes back 1-6 messages in 25% | 644 | 592 | 603 | 568 |
| A block that moves with the last message | 8,103 | 1,381 | 181 | 82 |
| Tool results shortened after 6 turns | 6,885 | 6,885 | 165 | 165 |
| A rewrite at a random depth each time | 7,089 | 6,495 | 6,831 | 6,285 |

`learned_cut_test` replays patterns like these, `conv_cache_test` the retention.

**Does it pay for your client?** Look in the engine log:

```text
strata serve: learned cut: checkpoint at 15234 of 18011 tokens, in front of where this client rewrote its history before
strata serve: learned cut: resumed from it at 15234; without it from 7131: 8103 fewer tokens to read (9 of 11 cuts used)
```

The first line is the cost, the second the gain. No lines: the client does not
rewrite its history, or never in the same place twice, and the switch does nothing.
Many first lines and few second ones: turn it off.

## Validation environment

This section and the next are about the message boundary as first added, before its own slot.

- Two modified RTX 3080 20 GB cards; CUDA SM86, CUDA 13.1, Linux.
- Intel Xeon E5-2686 v4 (18 cores / 36 threads), about 94 GiB usable RAM.
- PCIe 3.0, no GPU peer-to-peer access; 17 expert-pool workers.
- Qwen3.8-Flash-Next IQ3_S, 131,072-token context, INT8 KV,
  32,768 resident KV cells.
- Medium thinking: 2,048-token reasoning cap, 8,192-token output cap.
- Physical GPU power limits stayed at 250 W and 280 W. No power increase.
- Historical performance tests used an isolated engine based on official
  v0.1.38 plus reviewed architectds/Strata changes (best, 05c0f36).
  This PR contains only our change, ported to official main (99f3dbd).
  The historical timings are NOT a measured speedup of this pure-upstream port.

## Historical benefit

Same-binary ABCCBA comparison, two repetitions per variant:

| Metric | On-demand boundary + 16K chunks | Anticipatory boundary + 32K chunks |
| --- | ---: | ---: |
| First complete 100-record edit | 17.236 s | 11.527 s |
| Three complete edits | 41.266 s | 35.802 s |
| Cold setup plus three edits | 58.688 s | 53.146 s |
| Eleven-case wall-time sum | 133.844 s | 127.983 s |

First-edit time fell by 33.1%; reused prefix grew from 22,016 to 32,831 tokens.
This is a COMBINED boundary-policy and chunk-size comparison, not the isolated
benefit of adding this checkpoint to pristine upstream.
Hot generation was unchanged (97.55 vs 97.60 tokens/s).
The mixed-suite reduction was 4.4%; ordinary cold 8K requests cost about 0.2 s more.

The historical comparison passed 77 task/cache checks and cancellation/recovery.
A separate safety arm for the adopted 32K choice passed 22 task/cache checks,
including 120K, image-history isolation, and cancellation/recovery.

## Validation and related work

- Standalone selector test passes all 21 cases, without assertions that disappear
  in Release builds.
- Linux compile/link against pure official main (99f3dbd) passed. No engine
  was started and no production settings were changed.
- PR #614 checkpoints an already-reached chunk near the tail without splitting it.
  This proposal chooses a message boundary, which can split chunks. They solve
  related cases with different cost and numerical tradeoffs.
- Chunk geometry can change floating-point results. No pure-upstream bitwise
  parity or isolated upstream speedup is claimed. Keep draft until validated.
