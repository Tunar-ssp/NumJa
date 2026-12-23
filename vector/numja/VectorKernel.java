package numja;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorSpecies;

// Matrix multiplication with the Java Vector API: one instruction works on many numbers at once.
// The API is still experimental ("incubator"), so this class is optional and not part of the library itself.
final class VectorKernel implements MatmulKernel {
    // The widest vectors of this CPU, for example 8 doubles or 16 floats with AVX-512.
    private static final VectorSpecies<Double> DOUBLES = DoubleVector.SPECIES_PREFERRED;
    private static final VectorSpecies<Float> FLOATS = FloatVector.SPECIES_PREFERRED;
    private static final int BLOCK_ROWS = 256;

    @Override
    public void multiply(double[] a, int startA, double[] b, int startB, double[] c, int startC,
                         int rows, int inner, int columns) {
        int lanes = DOUBLES.length();
        int width = 2 * lanes;
        int panels = (columns + width - 1) / width;
        long work = (long) rows * inner * columns;
        double[] packed = new double[Math.min(BLOCK_ROWS, inner) * panels * width];

        for (int top = 0; top < inner; top += BLOCK_ROWS) {
            int first = top;
            int depth = Math.min(BLOCK_ROWS, inner - top);
            // Copy this block of b into narrow panels, so that the kernel reads memory in a straight line.
            // The last panel is filled up with zeros.
            MatmulKernel.forRowBlocks(panels, work, (from, to) -> {
                for (int panel = from; panel < to; panel++) {
                    int length = Math.min(width, columns - panel * width);
                    for (int k = 0; k < depth; k++) {
                        int target = (panel * depth + k) * width;
                        System.arraycopy(b, startB + (first + k) * columns + panel * width, packed, target, length);
                        java.util.Arrays.fill(packed, target + length, target + width, 0);
                    }
                }
            });
            MatmulKernel.forRowBlocks(rows, work, (from, to) -> {
                double[] edge = new double[4 * width];
                for (int panel = 0; panel < panels; panel++) {
                    int length = Math.min(width, columns - panel * width);
                    int startPanel = panel * depth * width;
                    for (int i = from; i < to; i += 4) {
                        int count = Math.min(4, to - i);
                        int rowA = startA + i * inner + first;
                        int rowC = startC + i * columns + panel * width;
                        if (count == 4 && length == width) {
                            fourRows(a, rowA, inner, packed, startPanel, depth, c, rowC, columns);
                            continue;
                        }
                        // At the right and bottom edges, calculate next to c and add only the part that fits.
                        java.util.Arrays.fill(edge, 0);
                        for (int r = 0; r < count; r++) {
                            oneRow(a, rowA + r * inner, packed, startPanel, depth, edge, r * width);
                            for (int j = 0; j < length; j++) c[rowC + r * columns + j] += edge[r * width + j];
                        }
                    }
                }
            });
        }
    }

    // Calculates 4 rows and 2 vectors of c. All 8 sums stay in CPU registers until the end.
    private static void fourRows(double[] a, int rowA, int inner, double[] panel, int start, int depth,
                                 double[] c, int rowC, int columns) {
        int lanes = DOUBLES.length();
        DoubleVector c00 = DoubleVector.zero(DOUBLES), c01 = c00;
        DoubleVector c10 = c00, c11 = c00;
        DoubleVector c20 = c00, c21 = c00;
        DoubleVector c30 = c00, c31 = c00;
        for (int k = 0; k < depth; k++) {
            DoubleVector b0 = DoubleVector.fromArray(DOUBLES, panel, start + 2 * k * lanes);
            DoubleVector b1 = DoubleVector.fromArray(DOUBLES, panel, start + (2 * k + 1) * lanes);
            // x.fma(b, c) is x * b + c in one instruction
            DoubleVector x = DoubleVector.broadcast(DOUBLES, a[rowA + k]);
            c00 = x.fma(b0, c00);
            c01 = x.fma(b1, c01);
            x = DoubleVector.broadcast(DOUBLES, a[rowA + inner + k]);
            c10 = x.fma(b0, c10);
            c11 = x.fma(b1, c11);
            x = DoubleVector.broadcast(DOUBLES, a[rowA + 2 * inner + k]);
            c20 = x.fma(b0, c20);
            c21 = x.fma(b1, c21);
            x = DoubleVector.broadcast(DOUBLES, a[rowA + 3 * inner + k]);
            c30 = x.fma(b0, c30);
            c31 = x.fma(b1, c31);
        }
        addTo(c, rowC, c00, c01);
        addTo(c, rowC + columns, c10, c11);
        addTo(c, rowC + 2 * columns, c20, c21);
        addTo(c, rowC + 3 * columns, c30, c31);
    }

    private static void oneRow(double[] a, int rowA, double[] panel, int start, int depth, double[] c, int rowC) {
        int lanes = DOUBLES.length();
        DoubleVector c0 = DoubleVector.zero(DOUBLES), c1 = c0;
        for (int k = 0; k < depth; k++) {
            DoubleVector x = DoubleVector.broadcast(DOUBLES, a[rowA + k]);
            c0 = x.fma(DoubleVector.fromArray(DOUBLES, panel, start + 2 * k * lanes), c0);
            c1 = x.fma(DoubleVector.fromArray(DOUBLES, panel, start + (2 * k + 1) * lanes), c1);
        }
        addTo(c, rowC, c0, c1);
    }

    private static void addTo(double[] c, int position, DoubleVector v0, DoubleVector v1) {
        int lanes = DOUBLES.length();
        v0.add(DoubleVector.fromArray(DOUBLES, c, position)).intoArray(c, position);
        v1.add(DoubleVector.fromArray(DOUBLES, c, position + lanes)).intoArray(c, position + lanes);
    }

    //---------------------------The same for float32----------------------

    @Override
    public void multiply(float[] a, int startA, float[] b, int startB, float[] c, int startC,
                         int rows, int inner, int columns) {
        int lanes = FLOATS.length();
        int width = 2 * lanes;
        int panels = (columns + width - 1) / width;
        long work = (long) rows * inner * columns;
        float[] packed = new float[Math.min(BLOCK_ROWS, inner) * panels * width];

        for (int top = 0; top < inner; top += BLOCK_ROWS) {
            int first = top;
            int depth = Math.min(BLOCK_ROWS, inner - top);
            // Copy this block of b into narrow panels, so that the kernel reads memory in a straight line.
            // The last panel is filled up with zeros.
            MatmulKernel.forRowBlocks(panels, work, (from, to) -> {
                for (int panel = from; panel < to; panel++) {
                    int length = Math.min(width, columns - panel * width);
                    for (int k = 0; k < depth; k++) {
                        int target = (panel * depth + k) * width;
                        System.arraycopy(b, startB + (first + k) * columns + panel * width, packed, target, length);
                        java.util.Arrays.fill(packed, target + length, target + width, 0);
                    }
                }
            });
            MatmulKernel.forRowBlocks(rows, work, (from, to) -> {
                float[] edge = new float[4 * width];
                for (int panel = 0; panel < panels; panel++) {
                    int length = Math.min(width, columns - panel * width);
                    int startPanel = panel * depth * width;
                    for (int i = from; i < to; i += 4) {
                        int count = Math.min(4, to - i);
                        int rowA = startA + i * inner + first;
                        int rowC = startC + i * columns + panel * width;
                        if (count == 4 && length == width) {
                            fourRows(a, rowA, inner, packed, startPanel, depth, c, rowC, columns);
                            continue;
                        }
                        // At the right and bottom edges, calculate next to c and add only the part that fits.
                        java.util.Arrays.fill(edge, 0);
                        for (int r = 0; r < count; r++) {
                            oneRow(a, rowA + r * inner, packed, startPanel, depth, edge, r * width);
                            for (int j = 0; j < length; j++) c[rowC + r * columns + j] += edge[r * width + j];
                        }
                    }
                }
            });
        }
    }

    // Calculates 4 rows and 2 vectors of c. All 8 sums stay in CPU registers until the end.
    private static void fourRows(float[] a, int rowA, int inner, float[] panel, int start, int depth,
                                 float[] c, int rowC, int columns) {
        int lanes = FLOATS.length();
        FloatVector c00 = FloatVector.zero(FLOATS), c01 = c00;
        FloatVector c10 = c00, c11 = c00;
        FloatVector c20 = c00, c21 = c00;
        FloatVector c30 = c00, c31 = c00;
        for (int k = 0; k < depth; k++) {
            FloatVector b0 = FloatVector.fromArray(FLOATS, panel, start + 2 * k * lanes);
            FloatVector b1 = FloatVector.fromArray(FLOATS, panel, start + (2 * k + 1) * lanes);
            // x.fma(b, c) is x * b + c in one instruction
            FloatVector x = FloatVector.broadcast(FLOATS, a[rowA + k]);
            c00 = x.fma(b0, c00);
            c01 = x.fma(b1, c01);
            x = FloatVector.broadcast(FLOATS, a[rowA + inner + k]);
            c10 = x.fma(b0, c10);
            c11 = x.fma(b1, c11);
            x = FloatVector.broadcast(FLOATS, a[rowA + 2 * inner + k]);
            c20 = x.fma(b0, c20);
            c21 = x.fma(b1, c21);
            x = FloatVector.broadcast(FLOATS, a[rowA + 3 * inner + k]);
            c30 = x.fma(b0, c30);
            c31 = x.fma(b1, c31);
        }
        addTo(c, rowC, c00, c01);
        addTo(c, rowC + columns, c10, c11);
        addTo(c, rowC + 2 * columns, c20, c21);
        addTo(c, rowC + 3 * columns, c30, c31);
    }

    private static void oneRow(float[] a, int rowA, float[] panel, int start, int depth, float[] c, int rowC) {
        int lanes = FLOATS.length();
        FloatVector c0 = FloatVector.zero(FLOATS), c1 = c0;
        for (int k = 0; k < depth; k++) {
            FloatVector x = FloatVector.broadcast(FLOATS, a[rowA + k]);
            c0 = x.fma(FloatVector.fromArray(FLOATS, panel, start + 2 * k * lanes), c0);
            c1 = x.fma(FloatVector.fromArray(FLOATS, panel, start + (2 * k + 1) * lanes), c1);
        }
        addTo(c, rowC, c0, c1);
    }

    private static void addTo(float[] c, int position, FloatVector v0, FloatVector v1) {
        int lanes = FLOATS.length();
        v0.add(FloatVector.fromArray(FLOATS, c, position)).intoArray(c, position);
        v1.add(FloatVector.fromArray(FLOATS, c, position + lanes)).intoArray(c, position + lanes);
    }
}
