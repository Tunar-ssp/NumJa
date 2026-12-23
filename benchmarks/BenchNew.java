import numja.ndarray;
import numja.np;

public class BenchNew {
    public static void main(String[] args) {
        np.random.seed(1);
        for (int n : new int[] {128, 512, 1024}) {
            ndarray a = np.random.rand(n, n);
            ndarray b = np.random.rand(n, n);
            Bench.measure("matmul float64 " + n, () -> np.matmul(a, b));
            ndarray a32 = a.astype(np.float32);
            ndarray b32 = b.astype(np.float32);
            Bench.measure("matmul float32 " + n, () -> np.matmul(a32, b32));
        }
        ndarray a = np.random.rand(1000, 1000);
        ndarray b = np.random.rand(1000, 1000);
        ndarray row = np.random.rand(1000);
        ndarray column = np.random.rand(1000, 1);
        Bench.measure("add (1000,1000) + (1000,1000)", () -> a.add(b));
        Bench.measure("add (1000,1000) + (1000,)", () -> a.add(row));
        Bench.measure("add (1000,1000) + (1000,1)", () -> a.add(column));
        Bench.measure("sum of (1000,1000)", () -> a.sum());
        Bench.measure("sum of (1000,1000) axis 0", () -> a.sum(0));
        Bench.measure("sum of (1000,1000) axis 1", () -> a.sum(1));
    }
}
