package mnist;

import java.io.IOException;
import numja.ndarray;
import numja.nn.CoreJa;
import numja.nn.Dataset;

public class EvaluateMnist {
    public static void main(String[] args) throws IOException {
        CoreJa model = TrainMnist.newModel();
        model.load(TrainMnist.MODEL_FOLDER);
        Dataset test = MnistData.loadTest(TrainMnist.DATA_FOLDER);

        ndarray predictions = model.predict(test.x);
        long correct = predictions.eq(test.y).sum().itemLong();
        System.out.printf("TEST ACCURACY: %.2f%% (%d of %d)%n", correct * 100.0 / test.size(), correct, test.size());
        System.out.println("Confusion matrix (row = correct digit, column = predicted digit):");
        System.out.println(CoreJa.confusionMatrix(test.y, predictions, MnistData.CLASSES));
    }
}
