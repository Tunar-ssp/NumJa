package numja;

// The heavy part of a matrix multiplication: c += a . b for packed matrices.
// There are two versions: PlainKernel, and VectorKernel in the optional "vector" folder.
interface MatmulKernel {
    void multiply(double[] a, int startA, double[] b, int startB, double[] c, int startC,
                  int rows, int inner, int columns);

    void multiply(float[] a, int startA, float[] b, int startB, float[] c, int startC,
                  int rows, int inner, int columns);

    // Uses the vector version if it is on the classpath and Java was started with
    // --add-modules jdk.incubator.vector. In every other case the plain version works too.
    static MatmulKernel load() {
        try {
            return (MatmulKernel) Class.forName("numja.VectorKernel").getDeclaredConstructor().newInstance();
        } catch (ReflectiveOperationException | LinkageError e) {
            return new PlainKernel();
        }
    }

    // Splits the rows over the processor cores. Small products are faster on one core.
    static void forRowBlocks(int rows, long work, RowBlock block) {
        if (work < 100_000) {
            block.run(0, rows);
            return;
        }
        // A few blocks per core, so a slow core does not keep the others waiting. A multiple of 4 rows.
        int blocks = 4 * Runtime.getRuntime().availableProcessors();
        int size = Math.max(4, (rows / blocks + 3) / 4 * 4);
        java.util.stream.IntStream.range(0, (rows + size - 1) / size).parallel()
            .forEach(i -> block.run(i * size, Math.min(rows, (i + 1) * size)));
    }

    interface RowBlock {
        void run(int from, int to);
    }
}
