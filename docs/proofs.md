# Proofs

A test tries some inputs. A proof covers every one. The rules a fair match depends on are proven with [CBMC](https://github.com/diffblue/cbmc), which turns a C program and its claims into one large formula and shows that no input makes a claim false, or finds an input that does.

The rules live in `src/neu/core` as small `static inline` functions in C. The game includes the same headers that the proofs do, so there is no second model that could drift from the code. In one place, the sums of the bots' network, the game takes a faster way than the proven functions; see [What is not covered](#what-is-not-covered).

```sh
tools/prove.py              # every proof, about three minutes
tools/prove.py --list       # what each one shows
tools/prove.py --check      # show that the proofs can fail
tools/prove.py --trace wire # print an input that breaks a claim, if there is one
```

`ctest` runs them too, as `proof.<name>`, when CBMC 6.6 or later is installed.

| Proof | Shows | For |
| --- | --- | --- |
| `wire` | No packet reads out of bounds. Every packet of this version that is accepted holds only values in range and encodes back to the same bytes. Every message decodes back to itself | Every packet UDP can carry, and every message with values in range |
| `hidden` | What a snapshot says of the fighters is the same, byte for byte, wherever an opponent stands that its client may not see, and whatever it aims at or carries. Only the scoreboard tells of it: out or not, and its eliminations | Any two rounds that differ only there |
| `handshake` | Nobody takes over or ends a held seat without its client's token or key. Snapshots go only to an address that has returned the seat's key | Any packets, from anyone, in any order |
| `orders` | No order is applied twice, or after a later one. Every tap of an order that waits for its tick counts, and only once | Any packets lost, repeated, late or forged |
| `queue` | A burst that overfills a seat's queue changes no tick's order | Bursts of any length |
| `protocol` | A client applies every event of a round once and in order, and gets the next six, or all that are left, whenever one packet each way gets through | Any loss, delay, repeats and reordering |
| `weapon` | Ammunition, reload and rate of fire stay in range, and a fighter fires at most 675 times in a round | Any keys, for a whole round |
| `round` | A fighter is out when another one hit it, and only then. Each elimination counts once, for one shooter. A round lasts 90 seconds at most; the side with more fighters left wins, and an equal number is a draw. Nothing changes a result once there is one. Swapping the sides swaps the winner, and every client is told the same result | Any shots, for a whole round |
| `ground` | Whoever may stand somewhere is inside the arena and clear of every wall and shut gate. The four-lane wall test finds what the plain one finds. No broken wall or closing gate traps a fighter | Any map of up to 44 walls |
| `movement` | No move ends inside a wall, a gate or another fighter. Where the game leaves out that test on Frontline, nothing could have stopped the step | Any map, any commands. For the second part Frontline, with any cases broken and either gate open |
| `policy` | No sum in the learned bots' network can overflow, taken one weight at a time | Any weights and inputs, for layers of up to 511 inputs |
| `ring` | A queue over a fixed array never overwrites or loses an element | Rings of any size, used from both ends. The game adds at the back and takes from the front |
| `pool` | A pool never hands a slot out twice or loses one. The game has no pool yet | Pools of up to 8 slots |

Every proof also covers signed overflow, division by zero, shifts, array bounds and pointers in the functions it calls.

## How they reach any length of match

CBMC follows a program for a fixed number of steps, and a match has no fixed length. So most proofs are by induction. Take any state that satisfies the rule, allow one packet, tick or move, and show that the rule still holds. With the first state sound, every later one is.

`handshake` and `protocol` replace a seat's queue with `tests/proof/any_orders.h`, which does only what `orders` proves of the queue. `movement` replaces the map with any rule at all about where a fighter may stand. Its second case takes the real map, and `arena.c` as it ships, to prove the steps that go around the test.

## Showing that a proof can fail

A proof that assumes too much holds for anything. `tools/prove.py --check` asks more of each proof. It must hold as it is. In each case, some input must reach every claim. And the proof must fail for each fault that the script puts into a copy of a core header or of the movement code in `src/neu/world`, such as a snapshot that leaks an opponent's ammunition. Run it after changing a core or a proof. `-DNEU_TEST_IGNORED=ON` adds it to `ctest`.

## The same match on every machine

The C library's sine, cosine and arctangent differ in their last bits between systems. `src/neu/core/trig.h` replaces them with functions that use only operations IEEE 754 defines to the last bit. These are tested, not proven: `tests/world/trig_test.c` hashes every heading, pitch and step there is, 300,000 bearings and thousands of shots, and each build must get the same numbers. It also checks that nothing in `src/neu/world` or `src/neu/core` calls the C library's versions.

## What is not covered

- **The events of a round.** A shot that strikes scenery, and an elimination, are sent to everyone with the place they were fired from. That is what draws the tracer. So a client learns where a hidden opponent stood when it fired.
- **Six packets lost in a row.** Every packet repeats the last six orders. A tap is lost if every packet that carried it is lost, or arrives after a later one that no longer does. Orders that arrive while the match stands still are dropped with their taps.
- **Sight itself.** `hidden` takes as given which opponents a client may see. `neu_round_sees()` decides that, and tests cover it.
- **Which fighter a shot hits.** `round` takes that as given. `first_contact()` in `src/neu/world/arena/elimination.c` finds the first body or surface on the line of fire, and tests cover it.
- **Fallen armor.** A fallen robot can stop a shot. In multiplayer, the host uses [the original fall simulation](../src/neu/render/collapse.c) and decides every hit. Local matches use a [breakable ragdoll](../src/neu/render/collapse/ragdoll.h). Both simulations rely on C library maths outside the proofs.
- **Secrecy.** Packets have no encryption or signature. `handshake` shows that a seat demands its key; it does not stop someone who can read the traffic.
- **The vector form of the bots' network.** `src/neu/world/arena/elimination/policy.c` takes the sums of `neu/core/policy.h` eight weights at a time. `tests/world/arena/elimination/policy_test.c` compares it with the proven functions, up to the largest numbers a file can hold.
- **The compiler, and the code around the cores.** The proofs are about the source of the functions in `src/neu/core`. Their callers are covered by the tests.
