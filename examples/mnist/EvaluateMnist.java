package mnist;

import java.io.IOException;
import numja.CoreJa;
import numja.ndarray;

public class EvaluateMnist {
    public static void main(String[] args) throws IOException {
        CoreJa model = new CoreJa(MnistData.PIXELS, TrainMnist.HIDDEN_SIZE, MnistData.CLASSES);
        model.load(TrainMnist.MODEL_NAME);

        MnistData test = MnistData.loadTest(TrainMnist.DATA_FOLDER);
        int correct = countCorrect(model, test);
        System.out.printf("TEST ACCURACY: %.2f%% (%d of %d)%n",
            correct * 100.0 / test.size(), correct, test.size());
    }

    static int countCorrect(CoreJa model, MnistData data) {
        int[] indexes = data.indexes();
        int correct = 0;
        for (int i = 0; i < data.size(); i++) {
            ndarray probabilities = model.forward(data.images(indexes, i, i + 1));
            if (model.predict(probabilities) == data.label(i)) correct++;
        }
        return correct;
    }
}
