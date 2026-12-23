package numja;

import java.util.Arrays;
import java.util.stream.IntStream;
import numja.exceptions.DimensionMismatchException;

// Matrix multiplication with NumPy's rules for 1-dimensional and stacked arrays.
final class Matmul {
    private Matmul() {}

    static ndarray matmul(ndarray a, ndarray b) {
        if (a.ndim() == 0 || b.ndim() == 0) {
            throw new DimensionMismatchException("matmul(): arrays need at least 1 dimension, use multiply for numbers");
        }
        // A 1-dimensional array becomes a row on the left or a column on the right.
        ndarray x = a.ndim() == 1 ? a.reshape(1, a.shape[0]) : a;
        ndarray y = b.ndim() == 1 ? b.reshape(b.shape[0], 1) : b;
        int n = x.ndim();
        int m = y.ndim();
        if (x.shape[n - 1] != y.shape[m - 2]) {
            throw new DimensionMismatchException("matmul(): cannot multiply " + Shapes.format(a.shape) + " by "
                + Shapes.format(b.shape) + ", size " + y.shape[m - 2] + " is different from " + x.shape[n - 1]);
        }

        int rows = x.shape[n - 2];
        int inner = x.shape[n - 1];
        int columns = y.shape[m - 1];
        DType type = DType.promote(a.dtype(), b.dtype());

        // The axes before the last two are a stack of matrices, and they broadcast.
        int[] stack = Shapes.broadcast(Arrays.copyOf(x.shape, n - 2), Arrays.copyOf(y.shape, m - 2));
        // copy() makes the values of each matrix packed, which the loops below need.
        ndarray left = packed(x.cast(workType(type)).broadcastTo(append(stack, rows, inner)));
        ndarray right = packed(y.cast(workType(type)).broadcastTo(append(stack, inner, columns)));
        ndarray out = new ndarray(workType(type), append(stack, rows, columns));

        for (int i = 0; i < Shapes.size(stack); i++) {
            int startA = left.offset + i * rows * inner;
            int startB = right.offset + i * inner * columns;
            int startC = i * rows * columns;
            multiply(left.data, startA, right.data, startB, out.data, startC, rows, inner, columns, workType(type));
        }

        int[] shape = stack;
        if (a.ndim() > 1) shape = append(shape, rows);
        if (b.ndim() > 1) shape = append(shape, columns);
        return out.cast(type).reshape(shape);
    }

    private static DType workType(DType type) {
        return type.isFloat() ? type : DType.int64;
    }

    private static ndarray packed(ndarray a) {
        return a.isContiguous() ? a : a.copy();
    }

    private static int[] append(int[] shape, int... sizes) {
        int[] result = Arrays.copyOf(shape, shape.length + sizes.length);
        System.arraycopy(sizes, 0, result, shape.length, sizes.length);
        return result;
    }

    // The order i, k, j reads both matrices row by row, which the CPU cache likes.
    private static void multiply(Object a, int startA, Object b, int startB, Object c, int startC,
                                 int rows, int inner, int columns, DType type) {
        IntStream.range(0, rows).parallel().forEach(i -> {
            int rowA = startA + i * inner;
            int rowC = startC + i * columns;
            for (int k = 0; k < inner; k++) {
                int rowB = startB + k * columns;
                if (type == DType.float64) {
                    addScaled(((double[]) a)[rowA + k], (double[]) b, rowB, (double[]) c, rowC, columns);
                } else if (type == DType.float32) {
                    addScaled(((float[]) a)[rowA + k], (float[]) b, rowB, (float[]) c, rowC, columns);
                } else {
                    addScaled(((long[]) a)[rowA + k], (long[]) b, rowB, (long[]) c, rowC, columns);
                }
            }
        });
    }

    // c += value * b, for one row
    private static void addScaled(double value, double[] b, int startB, double[] c, int startC, int length) {
        for (int j = 0; j < length; j++) c[startC + j] += value * b[startB + j];
    }

    private static void addScaled(float value, float[] b, int startB, float[] c, int startC, int length) {
        for (int j = 0; j < length; j++) c[startC + j] += value * b[startB + j];
    }

    private static void addScaled(long value, long[] b, int startB, long[] c, int startC, int length) {
        for (int j = 0; j < length; j++) c[startC + j] += value * b[startB + j];
    }
}
