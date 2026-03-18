#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <xmmintrin.h> // Header for SSE
#include <immintrin.h> // Includes SSE/SSE2/SSE3/SSE4

#define N 2048

int main() {
    // 16-byte alignment is required for SSE
    float *A = (float*)_mm_malloc(N * N * sizeof(float), 16);
    float *B = (float*)_mm_malloc(N * N * sizeof(float), 16);
    float *C = (float*)_mm_malloc(N * N * sizeof(float), 16);

    for (int i = 0; i < N * N; i++) {
        A[i] = (float)(i % 100);
        B[i] = (float)(i % 100);
        C[i] = 0.0f;
    }

    printf("Starting SSE Optimized Multiply (Size %d)...\n", N);
    clock_t start = clock();

    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            // Broadcast A[i][k] to all 4 slots of an SSE register
            __m128 valA = _mm_set1_ps(A[i * N + k]);

            for (int j = 0; j < N; j += 4) {
                // Load 4 values from C and B
                __m128 valC = _mm_load_ps(&C[i * N + j]);
                __m128 valB = _mm_load_ps(&B[k * N + j]);

                // Multiply A[i][k] * B[k][j...j+3] and add to C
                // (Note: older CPUs use _mm_add_ps(_mm_mul_ps(...)) if FMA isn't supported)
                valC = _mm_add_ps(valC, _mm_mul_ps(valA, valB));

                _mm_store_ps(&C[i * N + j], valC);
            }
        }
    }

    clock_t end = clock();
    printf("Time: %f seconds\n", (double)(end - start) / CLOCKS_PER_SEC);

    _mm_free(A); _mm_free(B); _mm_free(C);
    return 0;
}

