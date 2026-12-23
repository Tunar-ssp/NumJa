package numja;

import numja.exceptions.InvalidShapeException;
import numja.exceptions.LinAlgException;

// Linear algebra, used as np.linalg.
public class LinearAlgebra {
    LinearAlgebra() {}

    // Square root of the sum of squares of all values.
    public ndarray norm(ndarray a) {
        return norm(a.reshape(a.size()), 0);
    }

    public ndarray norm(ndarray a, int axis) {
        ndarray x = a.cast(a.dtype().toFloat());
        return np.sqrt(x.multiply(x).sum(axis));
    }

    // Finds x with a . x = b
    public ndarray solve(ndarray a, ndarray b) {
        int n = checkSquare(a);
        if (b.ndim() < 1 || b.ndim() > 2 || b.shape[0] != n) {
            throw new InvalidShapeException("solve(): shapes " + Shapes.format(a.shape) + " and "
                + Shapes.format(b.shape) + " do not fit together");
        }
        int columns = b.ndim() == 1 ? 1 : b.shape[1];
        double[][] left = toRows(a);
        double[][] right = toRows(b.reshape(n, columns));

        if (eliminate(left, right) == 0) throw new LinAlgException("Singular matrix");
        // Now left has zeros below the diagonal, so the last unknown is known first. Go upward.
        for (int row = n - 1; row >= 0; row--) {
            for (int c = 0; c < columns; c++) {
                double value = right[row][c];
                for (int k = row + 1; k < n; k++) {
                    value -= left[row][k] * right[k][c];
                }
                right[row][c] = value / left[row][row];
            }
        }
        ndarray result = np.zeros(n, columns);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < columns; j++) result.set(i, j, right[i][j]);
        }
        DType type = DType.promote(a.dtype().toFloat(), b.dtype().toFloat());
        return result.reshape(b.shape).cast(type);
    }

    // The inverse is the solution of a . x = identity
    public ndarray inv(ndarray a) {
        int n = checkSquare(a);
        return solve(a, np.eye(n)).cast(a.dtype().toFloat());
    }

    public ndarray det(ndarray a) {
        checkSquare(a);
        double[][] rows = toRows(a);
        return np.full(new int[0], eliminate(rows, new double[rows.length][0]), a.dtype().toFloat());
    }

    // Gaussian elimination: makes every value below the diagonal 0, and does the same steps on "right".
    // Returns the determinant, which is 0 when the matrix is singular.
    private static double eliminate(double[][] left, double[][] right) {
        int n = left.length;
        double determinant = 1;
        for (int column = 0; column < n; column++) {
            // Pivoting: use the row with the largest value here, because dividing by a tiny number loses precision.
            int pivot = column;
            for (int row = column + 1; row < n; row++) {
                if (Math.abs(left[row][column]) > Math.abs(left[pivot][column])) pivot = row;
            }
            if (left[pivot][column] == 0) return 0;
            if (pivot != column) {
                swap(left, pivot, column);
                swap(right, pivot, column);
                determinant = -determinant; // every row swap changes the sign
            }
            determinant *= left[column][column];

            for (int row = column + 1; row < n; row++) {
                double factor = left[row][column] / left[column][column];
                for (int k = column; k < n; k++) left[row][k] -= factor * left[column][k];
                for (int k = 0; k < right[row].length; k++) right[row][k] -= factor * right[column][k];
            }
        }
        return determinant;
    }

    private static void swap(double[][] rows, int i, int j) {
        double[] temp = rows[i];
        rows[i] = rows[j];
        rows[j] = temp;
    }

    private static int checkSquare(ndarray a) {
        if (a.ndim() != 2 || a.shape[0] != a.shape[1]) {
            throw new LinAlgException("the array must be a square matrix, but the shape is " + Shapes.format(a.shape));
        }
        return a.shape[0];
    }

    private static double[][] toRows(ndarray a) {
        double[][] rows = new double[a.shape[0]][];
        for (int i = 0; i < rows.length; i++) {
            rows[i] = a.select(0, i).toDoubleArray();
        }
        return rows;
    }
}
