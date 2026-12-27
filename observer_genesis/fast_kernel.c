/* Tiny zero-dependency C accelerator for BitObserver DAG evaluation & roll-out.
 * Compiled via: gcc -O3 -shared -fPIC fast_kernel.c -o libfast_kernel.so
 *
 * Wire layout at step t (predicting bits[t] from bits[0..t-1]):
 *   0 .. n_taps - 1                        : lag taps bits[t - tap_lags[k]]
 *   n_taps .. n_taps + n_state - 1         : recurrent state bits s[0..n_state-1]
 *   n_taps + n_state .. + n_gates - 1      : Boolean gate outputs
 *
 * Gate ops:
 *   0 = COPY(a)
 *   1 = NOT(a)
 *   2 = XOR(a, b)
 *   3 = AND(a, b)
 *   4 = NOR(a, b)
 *   5 = OR(a, b)
 */

#include <stdint.h>
#include <stddef.h>

static inline uint8_t eval_gate(int op, uint8_t a, uint8_t b) {
    switch (op) {
        case 0: return a;
        case 1: return a ^ 1u;
        case 2: return a ^ b;
        case 3: return a & b;
        case 4: return (a | b) ^ 1u;
        case 5: return a | b;
        default: return a;
    }
}

/* Run observer DAG over bitstring `bits` of length `n` starting at `start`.
 * Outputs:
 *   states_out[t] = observable context index in [0, 2^n_obs - 1] used to predict bits[t]
 *   n0_out[s], n1_out[s] = empirical counts of bits[t]=0 and bits[t]=1 in state s
 */
void run_observer_stream(
    const uint8_t *bits,
    int n,
    int start,
    const int *tap_lags,
    int n_taps,
    int n_state,
    const int *gate_ops,
    const int *gate_in1,
    const int *gate_in2,
    int n_gates,
    const int *obs_wires,
    int n_obs,
    const int *next_state_wires,
    int *states_out,
    int *n0_out,
    int *n1_out
) {
    uint8_t wires[64];
    uint8_t state[8] = {0};
    int n_states = 1 << n_obs;
    for (int s = 0; s < n_states; ++s) {
        n0_out[s] = 0;
        n1_out[s] = 0;
    }
    for (int t = 0; t < start && t < n; ++t) {
        states_out[t] = 0;
    }

    for (int t = start; t < n; ++t) {
        int w = 0;
        for (int k = 0; k < n_taps; ++k) {
            int idx = t - tap_lags[k];
            wires[w++] = (idx >= 0) ? bits[idx] : 0u;
        }
        for (int k = 0; k < n_state; ++k) {
            wires[w++] = state[k];
        }
        for (int g = 0; g < n_gates; ++g) {
            uint8_t a = wires[gate_in1[g]];
            uint8_t b = wires[gate_in2[g]];
            wires[w++] = eval_gate(gate_ops[g], a, b);
        }

        int obs_idx = 0;
        for (int k = 0; k < n_obs; ++k) {
            obs_idx = (obs_idx << 1) | (int)wires[obs_wires[k]];
        }
        states_out[t] = obs_idx;

        if (bits[t]) {
            n1_out[obs_idx] += 1;
        } else {
            n0_out[obs_idx] += 1;
        }

        /* Update recurrent state AFTER observing bits[t]?
         * Wait: obs_idx uses taps up to bits[t-1] and state[t-1].
         * We update state for step t+1 using the SAME wires (which already see bits[t-1])
         * OR after revealing bits[t]: here taps[k] >= 1 means wire k is bits[t - tap_lags[k]].
         * Since at step t+1 the taps shift by +1, updating state_{t} from (state_{t-1}, bits[t-1])
         * keeps every gate causal (using only bits[< t]) AND lets a 1-tap(lag=1) + 1-state-bit
         * observer compute s_t = AND(b_{t-1}, NOT(s_{t-1})) cleanly!
         */
        uint8_t next_s[8];
        for (int k = 0; k < n_state; ++k) {
            next_s[k] = wires[next_state_wires[k]];
        }
        for (int k = 0; k < n_state; ++k) {
            state[k] = next_s[k];
        }
    }
}

/* Free-running generative simulation of length `n` using emission probs `p1_by_state`
 * and uniform [0, 1) draws `u_rand` of length `n`.
 */
void generate_observer_stream(
    int n,
    int start,
    const uint8_t *seed_prefix,
    const int *tap_lags,
    int n_taps,
    int n_state,
    const int *gate_ops,
    const int *gate_in1,
    const int *gate_in2,
    int n_gates,
    const int *obs_wires,
    int n_obs,
    const int *next_state_wires,
    const double *p1_by_state,
    const double *u_rand,
    uint8_t *bits_out
) {
    uint8_t wires[64];
    uint8_t state[8] = {0};

    for (int t = 0; t < start && t < n; ++t) {
        bits_out[t] = seed_prefix[t];
    }

    for (int t = start; t < n; ++t) {
        int w = 0;
        for (int k = 0; k < n_taps; ++k) {
            int idx = t - tap_lags[k];
            wires[w++] = (idx >= 0) ? bits_out[idx] : 0u;
        }
        for (int k = 0; k < n_state; ++k) {
            wires[w++] = state[k];
        }
        for (int g = 0; g < n_gates; ++g) {
            uint8_t a = wires[gate_in1[g]];
            uint8_t b = wires[gate_in2[g]];
            wires[w++] = eval_gate(gate_ops[g], a, b);
        }

        int obs_idx = 0;
        for (int k = 0; k < n_obs; ++k) {
            obs_idx = (obs_idx << 1) | (int)wires[obs_wires[k]];
        }

        bits_out[t] = (u_rand[t] < p1_by_state[obs_idx]) ? 1u : 0u;

        uint8_t next_s[8];
        for (int k = 0; k < n_state; ++k) {
            next_s[k] = wires[next_state_wires[k]];
        }
        for (int k = 0; k < n_state; ++k) {
            state[k] = next_s[k];
        }
    }
}
