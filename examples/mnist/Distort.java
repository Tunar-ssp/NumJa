package mnist;

import java.util.Random;
import java.util.stream.IntStream;
import numja.ndarray;
import numja.nn.Dataset;
import numja.np;

//Bends, rotates and stretches the digits a little, so every epoch the network sees different handwriting
public class Distort {
    private static final int SIZE = 28;
    private static final int GRID = 4;

    private Distort() {}

    public static Dataset apply(Dataset data, long seed) {
        double[] in = data.x.toDoubleArray();
        float[] out = new float[in.length];
        IntStream.range(0, data.size()).parallel()
            .forEach(i -> distort(in, out, i * SIZE * SIZE, new Random(seed * 1_000_003 + i)));
        return new Dataset(np.array(out).reshape(data.size(), SIZE * SIZE), data.y);
    }

    private static void distort(double[] in, float[] out, int start, Random random) {
        double angle = Math.toRadians(between(random, 15));
        double scaleX = 1 + between(random, 0.2);
        double scaleY = 1 + between(random, 0.15);
        double shear = between(random, 0.3);
        double taper = between(random, 0.35); //top wider than bottom, or the opposite
        double moveX = between(random, 1.5);
        double moveY = between(random, 1.5);

        //Random push for a few points, everything between them is interpolated
        double[][] pushX = new double[GRID + 1][GRID + 1];
        double[][] pushY = new double[GRID + 1][GRID + 1];
        for (int i = 0; i <= GRID; i++) {
            for (int j = 0; j <= GRID; j++) {
                pushX[i][j] = between(random, 2);
                pushY[i][j] = between(random, 2);
            }
        }

        double center = (SIZE - 1) / 2.0;
        for (int row = 0; row < SIZE; row++) {
            for (int col = 0; col < SIZE; col++) {
                double gridY = row * GRID / (double) SIZE;
                double gridX = col * GRID / (double) SIZE;
                double y = row - center + interpolate(pushY, gridY, gridX);
                double x = col - center + interpolate(pushX, gridY, gridX) + shear * y;
                x *= 1 + taper * y / center;
                double fromX = (Math.cos(angle) * x - Math.sin(angle) * y) * scaleX + center + moveX;
                double fromY = (Math.sin(angle) * x + Math.cos(angle) * y) * scaleY + center + moveY;
                out[start + row * SIZE + col] = (float) pixel(in, start, fromY, fromX);
            }
        }
    }

    private static double between(Random random, double limit) {
        return (random.nextDouble() * 2 - 1) * limit;
    }

    private static double interpolate(double[][] values, double y, double x) {
        int i = (int) y;
        int j = (int) x;
        double dy = y - i;
        double dx = x - j;
        return (values[i][j] * (1 - dx) + values[i][j + 1] * dx) * (1 - dy)
            + (values[i + 1][j] * (1 - dx) + values[i + 1][j + 1] * dx) * dy;
    }

    private static double pixel(double[] in, int start, double y, double x) {
        int i = (int) Math.floor(y);
        int j = (int) Math.floor(x);
        if (i < 0 || j < 0 || i >= SIZE - 1 || j >= SIZE - 1) return 0;
        int p = start + i * SIZE + j;
        double dy = y - i;
        double dx = x - j;
        return (in[p] * (1 - dx) + in[p + 1] * dx) * (1 - dy)
            + (in[p + SIZE] * (1 - dx) + in[p + SIZE + 1] * dx) * dy;
    }
}
