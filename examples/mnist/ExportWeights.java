package mnist;

import java.io.IOException;
import numja.CoreJa;

public class ExportWeights {
    public static void main(String[] args) throws IOException {
        CoreJa model = new CoreJa(MnistData.PIXELS, TrainMnist.HIDDEN_SIZE, MnistData.CLASSES);
        model.load(TrainMnist.MODEL_NAME);
        model.exportToJSON("weights.json");
        System.out.println("Wrote weights.json");
    }
}
