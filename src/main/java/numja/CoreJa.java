package numja;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Random;
import numja.exceptions.InvalidShapeException;

// A neural network with one hidden layer:
//   input -> W1, b1 -> relu -> W2, b2 -> softmax -> probabilities
// Every row of the input is one sample, so a batch of n samples is an (n, inputSize) array.
public class CoreJa {
    private final int inputSize;
    private final int hiddenSize;
    private final int outputSize;

    public ndarray W1, b1, W2, b2;

    // Saved by forward() because backward() needs them.
    private ndarray input_stored, a1;
    // Gradients: computed by backward(), used by step().
    ndarray dW1, db1, dW2, db2;

    public CoreJa(int inputSize, int hiddenSize, int outputSize) {
        this(inputSize, hiddenSize, outputSize, new Random());
    }

    // Pass new Random(seed) to start from the same weights every run.
    public CoreJa(int inputSize, int hiddenSize, int outputSize, Random rand) {
        this.inputSize = inputSize;
        this.hiddenSize = hiddenSize;
        this.outputSize = outputSize;
        initializeWeights(rand);
    }

    private void initializeWeights(Random rand) {
        // He: relu turns about half of the values into 0, so the variance is 2/n instead of 1/n.
        this.W1 = np.randn(inputSize, hiddenSize, rand).multiply(Math.sqrt(2.0 / inputSize));
        this.b1 = np.zeros(1, hiddenSize);

        // Xavier: this layer is followed by softmax, not relu.
        this.W2 = np.randn(hiddenSize, outputSize, rand).multiply(Math.sqrt(2.0 / (hiddenSize + outputSize)));
        this.b2 = np.zeros(1, outputSize);
    }

    public ndarray relu(ndarray a) {
        return np.maximum(0, a);
    }

    public ndarray sigmoid(ndarray a) {
        // formula: 1 / (1 + exp(-a))
        ndarray expNegA = np.exp(a.multiply(-1.0));
        return np.divide(1.0, expNegA.add(1.0));
    }

    // Returns one row of probabilities per sample.
    public ndarray forward(ndarray input) {
        this.input_stored = input;
        ndarray z1 = addBias(np.dot(input, this.W1), this.b1);
        this.a1 = relu(z1);
        ndarray z2 = addBias(np.dot(this.a1, this.W2), this.b2);
        return np.softmax(z2, 1);
    }

    // Cross entropy: -log(probability given to the correct class), averaged over the batch.
    // target has a 1 in the column of the correct class and 0 everywhere else.
    public double calculateLoss(ndarray prediction, ndarray target) {
        // A probability can round down to exactly 0, and log(0) is -infinity.
        ndarray safe = np.maximum(prediction, 1e-12);
        return -np.sum(np.multiply(target, np.log(safe))) / prediction.shape()[0];
    }

    // output_error is (prediction - target).
    // That is exactly the gradient of softmax + cross entropy with respect to z2.
    public void backward(ndarray output_error) {
        int batchSize = output_error.shape()[0];
        // The loss is an average over the batch, so the gradients are too.
        ndarray error = output_error.divide(batchSize);

        // dW2 = a1.T * error
        this.dW2 = np.dot(this.a1.transpose(), error);
        this.db2 = sumRows(error);

        // hidden_error = (error * W2.T) * relu_derivative(z1)
        ndarray hidden_error = np.dot(error, this.W2.transpose());
        hidden_error = np.multiply(hidden_error, np.mask(this.a1, 0));
        this.dW1 = np.dot(this.input_stored.transpose(), hidden_error);
        this.db1 = sumRows(hidden_error);
    }

    public void step(double learningRate) {
        // W = W - (lr * gradient)
        this.W1 = this.W1.subtract(this.dW1.multiply(learningRate));
        this.b1 = this.b1.subtract(this.db1.multiply(learningRate));
        this.W2 = this.W2.subtract(this.dW2.multiply(learningRate));
        this.b2 = this.b2.subtract(this.db2.multiply(learningRate));
    }

    // Adds the same (1, n) bias to every row. Broadcasting will replace this.
    private static ndarray addBias(ndarray z, ndarray bias) {
        int rows = z.shape()[0];
        int columns = z.shape()[1];
        ndarray result = np.zeros(rows, columns);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < columns; j++) {
                result.set(i, j, z.get(i, j) + bias.get(0, j));
            }
        }
        return result;
    }

    // One bias is shared by every sample, so its gradient is the sum over the samples.
    private static ndarray sumRows(ndarray a) {
        int rows = a.shape()[0];
        int columns = a.shape()[1];
        ndarray result = np.zeros(1, columns);
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < columns; j++) {
                result.set(0, j, result.get(0, j) + a.get(i, j));
            }
        }
        return result;
    }

    public int predict(ndarray output) {
        return np.argmax(output);
    }

    public void save(String baseFilename) throws IOException {
        np.save(this.W1, baseFilename + "_W1.njz");
        np.save(this.b1, baseFilename + "_b1.njz");
        np.save(this.W2, baseFilename + "_W2.njz");
        np.save(this.b2, baseFilename + "_b2.njz");
    }

    public void load(String baseFilename) throws IOException {
        // Check all four files before changing the model, so a failed load leaves it as it was.
        ndarray newW1 = loadWeights(baseFilename + "_W1.njz", inputSize, hiddenSize);
        ndarray newB1 = loadWeights(baseFilename + "_b1.njz", 1, hiddenSize);
        ndarray newW2 = loadWeights(baseFilename + "_W2.njz", hiddenSize, outputSize);
        ndarray newB2 = loadWeights(baseFilename + "_b2.njz", 1, outputSize);
        this.W1 = newW1;
        this.b1 = newB1;
        this.W2 = newW2;
        this.b2 = newB2;
    }

    private static ndarray loadWeights(String filename, int rows, int columns) throws IOException {
        ndarray weights = np.load(filename);
        if (!Arrays.equals(weights.shape(), new int[] {rows, columns})) {
            throw new InvalidShapeException(filename + " has shape " + weights.shape()[0] + "x" + weights.shape()[1]
                + " but this model needs " + rows + "x" + columns);
        }
        return weights;
    }

    public void exportToJSON(String filename) throws IOException {
        String json = "{\"W1\":" + matrixToJSON(W1)
            + ",\"b1\":" + matrixToJSON(b1)
            + ",\"W2\":" + matrixToJSON(W2)
            + ",\"b2\":" + matrixToJSON(b2) + "}";
        Files.write(Paths.get(filename), json.getBytes(StandardCharsets.UTF_8));
    }

    private String matrixToJSON(ndarray arr) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < arr.shape()[0]; i++) {
            sb.append(i == 0 ? "[" : ",[");
            for (int j = 0; j < arr.shape()[1]; j++) {
                if (j > 0) sb.append(",");
                sb.append(arr.get(i, j));
            }
            sb.append("]");
        }
        return sb.append("]").toString();
    }
}
