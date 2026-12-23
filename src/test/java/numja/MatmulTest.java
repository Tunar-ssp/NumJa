package numja;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class MatmulTest {
    private final RandomGenerator random = new RandomGenerator(1);

    // The task "vectorTest" expects the vector version, the task "test" the plain one.
    @Test
    void usesTheExpectedKernel() {
        assertEquals(System.getProperty("numja.kernel", "PlainKernel"), Matmul.KERNEL.getClass().getSimpleName());
    }

    // Sizes around the edges of the blocks and vectors, where mistakes hide.
    @Test
    void blockedVersionsEqualTheSimpleDefinition() {
        int[][] sizes = {{1, 1, 1}, {3, 5, 7}, {4, 8, 16}, {5, 9, 17}, {33, 65, 31}, {64, 64, 64},
            {2, 300, 3}, {70, 257, 33}, {130, 40, 513}, {7, 1, 600}, {600, 3, 1}};
        for (int[] size : sizes) {
            ndarray a = random.randn(size[0], size[1]);
            ndarray b = random.randn(size[1], size[2]);
            ndarray expected = simple(a, b);
            Expected.assertSame(expected, np.matmul(a, b));
            assertClose(expected, np.matmul(a.astype(np.float32), b.astype(np.float32)), 1e-4);
            // Views: transposed, and starting in the middle of the data.
            Expected.assertSame(expected.T(), np.matmul(b.T(), a.T()));
        }
        ndarray big = random.randn(3, 20, 30);
        Expected.assertSame(simple(big.get("1"), big.get("2").T()), np.matmul(big.get("1"), big.get("2").T()));
    }

    private static ndarray simple(ndarray a, ndarray b) {
        ndarray result = np.zeros(a.shape()[0], b.shape()[1]);
        for (int i = 0; i < a.shape()[0]; i++) {
            for (int j = 0; j < b.shape()[1]; j++) {
                double sum = 0;
                for (int k = 0; k < b.shape()[0]; k++) sum += a.get(i, k) * b.get(k, j);
                result.set(i, j, sum);
            }
        }
        return result;
    }

    private static void assertClose(ndarray expected, ndarray actual, double tolerance) {
        assertEquals(np.float32, actual.dtype());
        assertEquals(0, np.abs(expected.sub(actual)).max().item(), tolerance);
    }
}
