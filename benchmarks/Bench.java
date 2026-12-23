import java.util.Arrays;
import java.util.Locale;

// Measures how long an action takes: warm up first, then report the median of many runs.
final class Bench {
    // Java starts slowly and compiles the busy code while it runs. Warm up until that is done.
    private static final double WARMUP_SECONDS = 3;
    private static final double MEASURE_SECONDS = 3;
    private static final int MIN_RUNS = 7;

    static Object result; // keeps the result alive, so Java cannot skip the work

    interface Action {
        Object run();
    }

    // Prints: name <tab> milliseconds
    static void measure(String name, Action action) {
        long end = System.nanoTime() + (long) (WARMUP_SECONDS * 1e9);
        while (System.nanoTime() < end) result = action.run();

        double[] times = new double[100_000];
        int runs = 0;
        end = System.nanoTime() + (long) (MEASURE_SECONDS * 1e9);
        while ((System.nanoTime() < end || runs < MIN_RUNS) && runs < times.length) {
            long start = System.nanoTime();
            result = action.run();
            times[runs++] = (System.nanoTime() - start) / 1e6;
        }
        times = Arrays.copyOf(times, runs);
        Arrays.sort(times);
        System.out.printf(Locale.ROOT, "%s\t%.4f%n", name, times[runs / 2]);
    }
}
