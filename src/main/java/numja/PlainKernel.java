package numja;

// Matrix multiplication in plain Java. Two ideas make it fast:
//
// 1. Blocks: b is cut into blocks that fit in the CPU cache, so a block is still there
//    when the next row of a needs it.
// 2. Separate small arrays that are all read at the same index j. Then Java knows that they do not
//    overlap and calculates many numbers with one instruction. With offsets such as b[start + j]
//    in one big array it does not do that, which was about 4 times slower.
final class PlainKernel implements MatmulKernel {
    private static final int BLOCK_ROWS = 64;
    private static final int BLOCK_COLUMNS = 1024;

    @Override
    public void multiply(double[] a, int startA, double[] b, int startB, double[] c, int startC,
                         int rows, int inner, int columns) {
        long work = (long) rows * inner * columns;
        for (int left = 0; left < columns; left += BLOCK_COLUMNS) {
            int firstColumn = left;
            int length = Math.min(BLOCK_COLUMNS, columns - left);
            for (int top = 0; top < inner; top += BLOCK_ROWS) {
                int firstRow = top;
                double[][] block = new double[Math.min(BLOCK_ROWS, inner - top)][length];
                for (int k = 0; k < block.length; k++) {
                    System.arraycopy(b, startB + (firstRow + k) * columns + firstColumn, block[k], 0, length);
                }
                MatmulKernel.forRowBlocks(rows, work, (from, to) -> {
                    double[] sum = new double[length];
                    for (int i = from; i < to; i++) {
                        int rowC = startC + i * columns + firstColumn;
                        System.arraycopy(c, rowC, sum, 0, length);
                        addRows(a, startA + i * inner + firstRow, block, sum);
                        System.arraycopy(sum, 0, c, rowC, length);
                    }
                });
            }
        }
    }

    // sum += a[k] * (row k of the block), for every k
    private static void addRows(double[] a, int rowA, double[][] block, double[] sum) {
        int k = 0;
        // Four rows at once: sum is read and written 4 times less often.
        for (; k + 4 <= block.length; k += 4) {
            addFour(a[rowA + k], block[k], a[rowA + k + 1], block[k + 1],
                a[rowA + k + 2], block[k + 2], a[rowA + k + 3], block[k + 3], sum);
        }
        for (; k < block.length; k++) {
            addOne(a[rowA + k], block[k], sum);
        }
    }

    private static void addFour(double a0, double[] b0, double a1, double[] b1,
                                double a2, double[] b2, double a3, double[] b3, double[] sum) {
        for (int j = 0; j < sum.length; j++) {
            sum[j] += a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
        }
    }

    private static void addOne(double a0, double[] b0, double[] sum) {
        for (int j = 0; j < sum.length; j++) {
            sum[j] += a0 * b0[j];
        }
    }

    //---------------------------The same for float32----------------------

    @Override
    public void multiply(float[] a, int startA, float[] b, int startB, float[] c, int startC,
                         int rows, int inner, int columns) {
        long work = (long) rows * inner * columns;
        for (int left = 0; left < columns; left += BLOCK_COLUMNS) {
            int firstColumn = left;
            int length = Math.min(BLOCK_COLUMNS, columns - left);
            for (int top = 0; top < inner; top += BLOCK_ROWS) {
                int firstRow = top;
                float[][] block = new float[Math.min(BLOCK_ROWS, inner - top)][length];
                for (int k = 0; k < block.length; k++) {
                    System.arraycopy(b, startB + (firstRow + k) * columns + firstColumn, block[k], 0, length);
                }
                MatmulKernel.forRowBlocks(rows, work, (from, to) -> {
                    float[] sum = new float[length];
                    for (int i = from; i < to; i++) {
                        int rowC = startC + i * columns + firstColumn;
                        System.arraycopy(c, rowC, sum, 0, length);
                        addRows(a, startA + i * inner + firstRow, block, sum);
                        System.arraycopy(sum, 0, c, rowC, length);
                    }
                });
            }
        }
    }

    // sum += a[k] * (row k of the block), for every k
    private static void addRows(float[] a, int rowA, float[][] block, float[] sum) {
        int k = 0;
        // Four rows at once: sum is read and written 4 times less often.
        for (; k + 4 <= block.length; k += 4) {
            addFour(a[rowA + k], block[k], a[rowA + k + 1], block[k + 1],
                a[rowA + k + 2], block[k + 2], a[rowA + k + 3], block[k + 3], sum);
        }
        for (; k < block.length; k++) {
            addOne(a[rowA + k], block[k], sum);
        }
    }

    private static void addFour(float a0, float[] b0, float a1, float[] b1,
                                float a2, float[] b2, float a3, float[] b3, float[] sum) {
        for (int j = 0; j < sum.length; j++) {
            sum[j] += a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
        }
    }

    private static void addOne(float a0, float[] b0, float[] sum) {
        for (int j = 0; j < sum.length; j++) {
            sum[j] += a0 * b0[j];
        }
    }
}
