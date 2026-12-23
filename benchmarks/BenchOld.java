import NumJa.ndarray;
import NumJa.np;

// The first version of NumJa. It has no broadcasting, no axis and only float64.
public class BenchOld {
    public static void main(String[] args) {
        for (int n : new int[] {128, 512, 1024}) {
            ndarray a = np.random(n, n);
            ndarray b = np.random(n, n);
            Bench.measure("matmul float64 " + n, () -> np.matmul(a, b));
        }
        ndarray a = np.random(1000, 1000);
        ndarray b = np.random(1000, 1000);
        Bench.measure("add (1000,1000) + (1000,1000)", () -> np.add(a, b));
        Bench.measure("sum of (1000,1000)", () -> np.sum(a));
    }
}
