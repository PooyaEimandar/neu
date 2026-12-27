/*
 * What every proof starts from. A proof is a C program that CBMC runs for every
 * value at once: a variable that is declared and not set can hold anything,
 * ASSUME narrows it, and PROVE must hold in every case left. CBMC also proves
 * that no line indexes out of bounds, overflows a signed number, or shifts too
 * far. Run them with tools/prove.py.
 */
#ifndef NEU_TESTS_PROOF_PROOF_H
#define NEU_TESTS_PROOF_PROOF_H

#include "neu/core/core.h"

#define ASSUME(condition) __CPROVER_assume(condition)
#ifdef REACH
/* tools/prove.py --check looks for claims that no input reaches. */
#define PROVE(condition, claim) __CPROVER_assert((condition) && false, claim)
#define NEVER(claim)
#else
#define PROVE(condition, claim) __CPROVER_assert(condition, claim)
/* No input gets here. */
#define NEVER(claim) __CPROVER_assert(false, claim)
#endif
/* If the first holds, so must the second. */
#define IMPLIES(a, b) (!(a) || (b))

/*
 * An arbitrary byte can be read as a bool that is neither true nor false. No
 * compiler makes one.
 */
#define ASSUME_BOOL(value) ASSUME((value) == 0 || (value) == 1)

#endif /* NEU_TESTS_PROOF_PROOF_H */
