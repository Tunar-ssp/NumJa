package numja.nn;

import java.util.List;
import numja.ndarray;
import numja.np;

//input . W + b
public class Dense extends Layer {
    private final Parameter W;
    private final Parameter b;
    private ndarray input;

    //He initialization, for ReLU
    public Dense(int inputSize, int outputSize) {
        this(inputSize, outputSize, Math.sqrt(2.0 / inputSize));
    }

    private Dense(int inputSize, int outputSize, double standardDeviation) {
        this.W = new Parameter("W", np.random.randn(inputSize, outputSize).mul(standardDeviation).astype(np.float32), true);
        this.b = new Parameter("b", np.zeros(new int[] {1, outputSize}, np.float32), true);
    }

    //Xavier initialization, for softmax, sigmoid and tanh
    public static Dense xavier(int inputSize, int outputSize) {
        return new Dense(inputSize, outputSize, Math.sqrt(2.0 / (inputSize + outputSize)));
    }

    @Override
    public ndarray forward(ndarray input, boolean training) {
        this.input = input;
        return input.dot(W.value).add(b.value);
    }

    @Override
    public ndarray backward(ndarray gradient) {
        W.gradient = input.T().dot(gradient);
        //b is shared by the whole batch, so we sum
        b.gradient = gradient.sum(0, true);
        return gradient.dot(W.value.T());
    }

    @Override
    public List<Parameter> parameters() {
        return List.of(W, b);
    }
}
