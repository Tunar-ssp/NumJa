package numja;
import java.util.Random;
import java.io.*;
import numja.exceptions.*;
public class np {

    public static ndarray array(double[][] data) {
        // Copy the input like NumPy does, so changing data later cannot change the array.
        int columns = data.length == 0 ? 0 : data[0].length;
        double[][] copy = new double[data.length][];
        for (int i = 0; i < data.length; i++) {
            if (data[i].length != columns) {
                throw new InvalidShapeException("array(): all rows must have the same length, but row 0 has "
                    + columns + " values and row " + i + " has " + data[i].length);
            }
            copy[i] = data[i].clone();
        }
        return new ndarray(copy);
    }

    // Every element-by-element operation on two arrays needs equal shapes.
    private static void checkSameShape(String operation, ndarray a, ndarray b) {
        int[] shapeA = a.shape();
        int[] shapeB = b.shape();
        if (shapeA[0] != shapeB[0] || shapeA[1] != shapeB[1]) {
            throw new InvalidShapeException(operation + ": shapes " + shapeA[0] + "x" + shapeA[1]
                + " and " + shapeB[0] + "x" + shapeB[1] + " must match");
        }
    }

    // Softmax of each row, so every row of a batch becomes its own set of probabilities.
    public static ndarray softmax(ndarray a) {
        return softmax(a, 1);
    }

    // axis 1 (or -1): each row sums to 1.   axis 0 (or -2): each column sums to 1.
    public static ndarray softmax(ndarray a, int axis) {
        if (axis < -2 || axis > 1) {
            throw new OutOfBoundsException("softmax(): axis " + axis + " is out of bounds for a 2-dimensional array");
        }
        if (axis == 0 || axis == -2) {
            return softmaxRows(a.transpose()).transpose();
        }
        return softmaxRows(a);
    }

    private static ndarray softmaxRows(ndarray a) {
        int r = a.shape()[0];
        int c = a.shape()[1];
        double[][] result = new double[r][c];

        for (int i = 0; i < r; i++) {
            // exp(1000) is infinity. Subtracting the max makes the largest exponent 0,
            // and does not change the answer because the factor exp(-max) cancels out.
            double max = Double.NEGATIVE_INFINITY;
            for (int j = 0; j < c; j++) {
                max = Math.max(max, a.get(i, j));
            }
            double sum = 0;
            for (int j = 0; j < c; j++) {
                result[i][j] = Math.exp(a.get(i, j) - max);
                sum += result[i][j];
            }
            for (int j = 0; j < c; j++) {
                result[i][j] /= sum;
            }
        }
        return new ndarray(result);
    }

    public static int argmax(ndarray a) {
        int r = a.shape()[0];
        int c = a.shape()[1];
        
        double maxVal = Double.NEGATIVE_INFINITY;
        int maxIndex = -1;

        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                double current = a.get(i, j);
                if (current > maxVal) {
                    maxVal = current;
                    maxIndex = (i * c) + j;
                }
            }
        }
        return maxIndex;
    }

    public static ndarray exp(ndarray a) {
        int r = a.shape()[0];
        int c = a.shape()[1];
        double[][] result = new double[r][c];
        
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                result[i][j] = Math.exp(a.get(i, j));
            }
        }
        return new ndarray(result);
    }

    public static ndarray log(ndarray a) {
        int r = a.shape()[0];
        int c = a.shape()[1];
        double[][] result = new double[r][c];

        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                result[i][j] = Math.log(a.get(i, j));
            }
        }
        return new ndarray(result);
    }
    public static ndarray maximum(ndarray a, ndarray b){
        int[] shapeA = a.shape();
        checkSameShape("Maximum", a, b);
        int t_row = shapeA[0];
        int t_col = shapeA[1];
        
        double[][] arr = new double[t_row][t_col];
        for(int i = 0; i < t_row; i++){
            for(int j = 0; j < t_col; j++){
                arr[i][j] = Math.max(a.get(i, j), b.get(i, j));
            }
        }
        return new ndarray(arr);
    }
    
    public static ndarray maximum(double a, ndarray b){
        int t_row = b.shape()[0];
        int t_col = b.shape()[1];
        
        double[][] arr = new double[t_row][t_col];
        for(int i = 0; i < t_row; i++){
            for(int j = 0; j < t_col; j++){
                arr[i][j] = Math.max(a, b.get(i, j));
            }
        }
        return new ndarray(arr);
    }
    
    public static ndarray maximum(ndarray a, double b){
        return maximum(b, a);
    }

    public static ndarray power(ndarray a, double p) {
        int r = a.shape()[0];
        int c = a.shape()[1];
        double[][] result = new double[r][c];
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                result[i][j] = Math.pow(a.get(i, j), p);
            }
        }
        return new ndarray(result);
    }

    public static double sum(ndarray a) {
        double total = 0;
        int r = a.shape()[0];
        int c = a.shape()[1];
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                total += a.get(i, j);
            }
        }
        return total;
    }

    
    public static ndarray zeros(int r, int c) {
        return new ndarray(r, c); 
    }

    public static ndarray ones(int r, int c) {
        ndarray arr=new ndarray(r, c);
        for(int i=0;i<r;i++){
            for(int j=0;j<c;j++){
                arr.set(i,j,1.0);
            }
        }
        return arr; 
    }

    
    public static ndarray random(int r, int c) {
        Random rand = new Random();
        ndarray arr=new ndarray(r, c);
        for(int i=0;i<r;i++){
            for(int j=0;j<c;j++){
                arr.set(i,j,rand.nextDouble());
            }
        }
        return arr; 
    }

    // Random numbers from the normal distribution (mean 0, standard deviation 1).
    public static ndarray randn(int r, int c) {
        return randn(r, c, new Random());
    }

    // Pass new Random(seed) to get the same numbers every run.
    public static ndarray randn(int r, int c, Random rand) {
        ndarray arr = new ndarray(r, c);
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                arr.set(i, j, rand.nextGaussian());
            }
        }
        return arr;
    }

    public static ndarray arange(double start, double end, double step) {
        int length = (int) Math.ceil((end - start) / step);
        double[][] arr = new double[1][length];
        for(int i = 0; i < length; i++) {
            arr[0][i] = start + i * step;
        }
        return new ndarray(arr);
    }

    public static ndarray arange(double end) {
        return arange(0, end, 1);
    }

    public static ndarray linspace(double start, double end, int num) {
        double[][] arr = new double[1][num];
        if(num == 1) {
            arr[0][0] = start;
        } else {
            double step = (end - start) / (num - 1);
            for(int i = 0; i < num; i++) {
                arr[0][i] = start + i * step;
            }
        }
        return new ndarray(arr);
    }

    //------ADD------

    public static ndarray add(ndarray a, ndarray b) {
        int[] shapeA = a.shape();
        checkSameShape("Add", a, b);
        int t_row=shapeA[0];
        int t_col=shapeA[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                
                val=a.get(i,j)+b.get(i,j);  
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray add(ndarray a, double b){

        int t_row=a.shape()[0];
        int t_col=a.shape()[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=a.get(i,j)+b;
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray add(double b,ndarray a){
        return add(a,b);
    }

    // public static ndarray  add(double a ,double b){
    // ??
        
    // }




    //------Multiply------

    public static ndarray multiply(ndarray a, ndarray b) {
        int[] shapeA = a.shape();
        checkSameShape("Multiply", a, b);
        int t_row=shapeA[0];
        int t_col=shapeA[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                
                val=a.get(i,j)*b.get(i,j);  
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray multiply(ndarray a, double b){

        int t_row=a.shape()[0];
        int t_col=a.shape()[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=a.get(i,j)*b;
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray multiply(double b,ndarray a){
        return multiply(a,b);
    }

    //------Subtract------

    public static ndarray subtract(ndarray a, ndarray b) {
        checkSameShape("Subtract", a, b);
        int[] shapeA = a.shape();
        int t_row=shapeA[0];
        int t_col=shapeA[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=a.get(i,j)-b.get(i,j);  
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray subtract(ndarray a, double b){
        int t_row=a.shape()[0];
        int t_col=a.shape()[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=a.get(i,j)-b;
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray subtract(double b,ndarray a){
        int t_row=a.shape()[0];
        int t_col=a.shape()[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=b-a.get(i,j);
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }

    //------Divide------

    public static ndarray divide(ndarray a, ndarray b) {
        checkSameShape("Divide", a, b);
        int[] shapeA = a.shape();
        int t_row=shapeA[0];
        int t_col=shapeA[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=a.get(i,j)/b.get(i,j);  
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray divide(ndarray a, double b){
        int t_row=a.shape()[0];
        int t_col=a.shape()[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=a.get(i,j)/b;
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray divide(double b,ndarray a){
        int t_row=a.shape()[0];
        int t_col=a.shape()[1];

        double[][] arr = new double[t_row][t_col];
        double val;
        for(int i=0;i<t_row;i++){
            for(int j=0;j<t_col;j++){
                val=b/a.get(i,j);
                arr[i][j]=val; 
            }
        }
        ndarray res=new ndarray(arr);
        return res;
    }
    public static ndarray mask(ndarray a, double threshold) {
        int r = a.shape()[0];
        int c = a.shape()[1];
        double[][] result = new double[r][c];
        
        for (int i = 0; i < r; i++) {
            for (int j = 0; j < c; j++) {
                result[i][j] = (a.get(i, j) > threshold) ? 1.0 : 0.0;
            }
        }
        return new ndarray(result);
    }

    //------------------Matrix Multiplication---------------------
    public static ndarray matmul(ndarray a, ndarray b) {

        int[] shapeA = a.shape();
        int[] shapeB = b.shape();

        int rowsA = shapeA[0];
        int colsA = shapeA[1];
        int rowsB = shapeB[0];
        int colsB = shapeB[1];

        if (colsA != rowsB) {
            throw new DimensionMismatchException(
                "Matmul(): cannot multiply " +
                rowsA + "x" + colsA +
                " by " +
                rowsB + "x" + colsB
            );
        }

        double[] dataA = a.flattenedData();
        double[] dataB = b.flattenedData();
        double[] result = new double[rowsA * colsB];

        // Parallel over rows of A
        java.util.stream.IntStream.range(0, rowsA)
            .parallel()
            .forEach(i -> {
                for (int k = 0; k < colsA; k++) {           
                    double valA = dataA[i * colsA + k];     
                    int rowOffsetB = k * colsB; 
                    int rowOffsetResult = i * colsB;                

                    for (int j = 0; j < colsB; j++) { 
                        result[rowOffsetResult + j] += 
                            valA * dataB[rowOffsetB + j]; 
                    } 
                }  
            });  

       
        double[][] result2D = new double[rowsA][colsB];

        for (int i = 0; i < rowsA; i++) { 
            for (int j = 0; j < colsB; j++) { 
                result2D[i][j] = result[i * colsB + j]; 
            }
        }

        return new ndarray(result2D);
    }

    public static ndarray dot(ndarray a, ndarray b) {
        return matmul(a, b); //same
    }

    //-------------Saving and Loading------------
    public static void save(ndarray arr, String filename) throws IOException {
        if (!filename.endsWith(".njz")) filename += ".njz";

        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(filename)))) {
            int[] shape = arr.shape();
            dos.writeInt(shape[0]); 
            dos.writeInt(shape[1]); 

            for (int i = 0; i < shape[0]; i++) {
                for (int j = 0; j < shape[1]; j++) {
                    dos.writeDouble(arr.get(i, j));
                }
            }
        }
    }

    public static ndarray load(String filename) throws IOException {
        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(filename)))) {
            int rows = dis.readInt();
            int cols = dis.readInt();

            double[][] data = new double[rows][cols];
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    data[i][j] = dis.readDouble();
                }
            }
            return new ndarray(data);
        }
    }
    public static ndarray loadCSV(String path, boolean hasHeader) throws IOException {
        java.util.List<double[]> rowsList = new java.util.ArrayList<>();
        
        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            if (hasHeader) br.readLine(); 
            
            String line;
            while ((line = br.readLine()) != null) {
                String[] values = line.split(",");
                double[] row = new double[values.length];
                for (int i = 0; i < values.length; i++) {
                    row[i] = Double.parseDouble(values[i]);
                }
                rowsList.add(row);
            }
        }

        double[][] data = new double[rowsList.size()][];
        for (int i = 0; i < rowsList.size(); i++) {
            data[i] = rowsList.get(i);
        }
        return new ndarray(data);
}



}


