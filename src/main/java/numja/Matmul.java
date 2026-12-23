package numja;

import java.util.Arrays;
import numja.exceptions.DimensionMismatchException;

// Matrix multiplication with NumPy's rules for 1-dimensional and stacked arrays.
final class Matmul {
    static final MatmulKernel KERNEL = MatmulKernel.load();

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
        // copy() makes the values of each matrix packed, which the kernel needs.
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

    private static void multiply(Object a, int startA, Object b, int startB, Object c, int startC,
                                 int rows, int inner, int columns, DType type) {
        if (type == DType.float64) {
            KERNEL.multiply((double[]) a, startA, (double[]) b, startB, (double[]) c, startC, rows, inner, columns);
        } else if (type == DType.float32) {
            KERNEL.multiply((float[]) a, startA, (float[]) b, startB, (float[]) c, startC, rows, inner, columns);
        } else {
            wholeNumbers((long[]) a, startA, (long[]) b, startB, (long[]) c, startC, rows, inner, columns);
        }
    }

    private static void wholeNumbers(long[] a, int startA, long[] b, int startB, long[] c, int startC,
                                     int rows, int inner, int columns) {
        for (int i = 0; i < rows; i++) {
            for (int k = 0; k < inner; k++) {
                long value = a[startA + i * inner + k];
                for (int j = 0; j < columns; j++) {
                    c[startC + i * columns + j] += value * b[startB + k * columns + j];
                }
            }
        }
    }
}
