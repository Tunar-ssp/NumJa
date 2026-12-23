package numja;

interface MatmulKernel {
    void multiply(double[] a, int startA, double[] b, int startB, double[] c, int startC,
                  int rows, int inner, int columns);

    void multiply(float[] a, int startA, float[] b, int startB, float[] c, int startC,
                  int rows, int inner, int columns);

    //VectorKernel is used only if it is on the classpath
    static MatmulKernel load() {
        try {
            return (MatmulKernel) Class.forName("numja.VectorKernel").getDeclaredConstructor().newInstance();
        } catch (ReflectiveOperationException | LinkageError e) {
            return new PlainKernel();
        }
    }

    static void forRowBlocks(int rows, long work, RowBlock block) {
        if (work < 100_000) {
            block.run(0, rows);
            return;
        }
        //A few blocks per core, so nobody waits for a slow one
        int blocks = 4 * Runtime.getRuntime().availableProcessors();
        int size = Math.max(4, (rows / blocks + 3) / 4 * 4);
        java.util.stream.IntStream.range(0, (rows + size - 1) / size).parallel()
            .forEach(i -> block.run(i * size, Math.min(rows, (i + 1) * size)));
    }

    interface RowBlock {
        void run(int from, int to);
    }
}
