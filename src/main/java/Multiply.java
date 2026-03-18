import java.io.*;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.MultipleInputs;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;

class Elem implements Writable {
    public short tag; // 0 for M, 1 for N
    public int index; // one of the indexes (the other is used as a key)
    public double value;

    Elem() {
    }

    Elem(short tag, int index, double value) {
        this.tag = tag;
        this.index = index;
        this.value = value;
    }

    @Override
    public void write(DataOutput out) throws IOException {
        out.writeShort(tag);
        out.writeInt(index);
        out.writeDouble(value);
    }

    @Override
    public void readFields(DataInput in) throws IOException {
        tag = in.readShort();
        index = in.readInt();
        value = in.readDouble();
    }
}

class Pair implements WritableComparable<Pair> {
    public int i;
    public int j;

    Pair() {
    }

    Pair(int i, int j) {
        this.i = i;
        this.j = j;
    }

    @Override
    public void write(DataOutput out) throws IOException {
        out.writeInt(i);
        out.writeInt(j);
    }

    @Override
    public void readFields(DataInput in) throws IOException {
        i = in.readInt();
        j = in.readInt();
    }

    @Override
    public int compareTo(Pair o) {
        int c = Integer.compare(this.i, o.i);
        return (c != 0) ? c : Integer.compare(this.j, o.j);
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof Pair))
            return false;
        Pair p = (Pair) o;
        return this.i == p.i && this.j == p.j;
    }

    @Override
    public int hashCode() {
        return 31 * i + j;
    }

    @Override
    public String toString() {
        return i + " " + j;
    }
}

public class Multiply {

    // Mapper for matrix M
    public static class MapM extends Mapper<LongWritable, Text, IntWritable, Elem> {
        private final IntWritable outKey = new IntWritable();
        private final Elem outVal = new Elem((short) 0, 0, 0.0);

        @Override
        protected void map(LongWritable k, Text v, Context ctx) throws IOException, InterruptedException {
            String line = v.toString().trim();
            if (line.isEmpty() || line.startsWith("#"))
                return;

            String[] parts = line.split("[,\\s]+");
            if (parts.length < 3)
                return;

            int i = Integer.parseInt(parts[0]);
            int j = Integer.parseInt(parts[1]);
            double val = Double.parseDouble(parts[2]);

            outKey.set(j);
            outVal.tag = 0;
            outVal.index = i;
            outVal.value = val;
            ctx.write(outKey, outVal);
        }
    }

    // Mapper for matrix N
    public static class MapN extends Mapper<LongWritable, Text, IntWritable, Elem> {
        private final IntWritable outKey = new IntWritable();
        private final Elem outVal = new Elem((short) 1, 0, 0.0);

        @Override
        protected void map(LongWritable k, Text v, Context ctx) throws IOException, InterruptedException {
            String line = v.toString().trim();
            if (line.isEmpty() || line.startsWith("#"))
                return;

            String[] parts = line.split("[,\\s]+");
            if (parts.length < 3)
                return;

            int i = Integer.parseInt(parts[0]);
            int j = Integer.parseInt(parts[1]);
            double val = Double.parseDouble(parts[2]);

            outKey.set(i);
            outVal.tag = 1;
            outVal.index = j;
            outVal.value = val;
            ctx.write(outKey, outVal);
        }
    }

    // Reducer 1: cross-multiply A (from M) and B (from N) for each shared index
    public static class ReduceJoinMultiply extends Reducer<IntWritable, Elem, Pair, DoubleWritable> {
        private final List<Elem> aList = new ArrayList<>();
        private final List<Elem> bList = new ArrayList<>();
        private final Pair outKey = new Pair();
        private final DoubleWritable outVal = new DoubleWritable();

        @Override
        protected void reduce(IntWritable sharedIdx, Iterable<Elem> values, Context ctx)
                throws IOException, InterruptedException {
            aList.clear();
            bList.clear();

            for (Elem e : values) {
                // Copy because Hadoop reuses objects
                Elem copy = new Elem(e.tag, e.index, e.value);
                if (copy.tag == 0)
                    aList.add(copy);
                else
                    bList.add(copy);
            }

            for (Elem a : aList) {
                for (Elem b : bList) {
                    double prod = a.value * b.value;
                    // Emit Pair(i,j) key so Job2 can use typed Pair keys
                    outKey.i = a.index;
                    outKey.j = b.index;
                    outVal.set(prod);
                    ctx.write(outKey, outVal);
                }
            }
        }
    }

    // Job 2: sum partial products per (i,j) using Pair as key
    public static class MapPass extends Mapper<LongWritable, Text, Pair, DoubleWritable> {
        private final Pair outKey = new Pair();
        private final DoubleWritable outVal = new DoubleWritable();

        @Override
        protected void map(LongWritable k, Text v, Context ctx) throws IOException, InterruptedException {
            String line = v.toString().trim();
            if (line.isEmpty())
                return;
            int tab = line.lastIndexOf('\t');
            if (tab < 0)
                return; // malformed
            String ij = line.substring(0, tab).trim();
            String valStr = line.substring(tab + 1).trim();

            String[] parts = ij.split("\\s+");
            if (parts.length < 2)
                return; // malformed
            try {
                int i = Integer.parseInt(parts[0]);
                int j = Integer.parseInt(parts[1]);
                outKey.i = i;
                outKey.j = j;
                outVal.set(Double.parseDouble(valStr));
                ctx.write(outKey, outVal);
            } catch (NumberFormatException e) {
            }
        }
    }

    // Reducer 2: sum all partials (now receives Pair keys)
    public static class ReduceSum extends Reducer<Pair, DoubleWritable, Text, NullWritable> {
        private final Text out = new Text();

        @Override
        protected void reduce(Pair key, Iterable<DoubleWritable> vals, Context ctx)
                throws IOException, InterruptedException {
            double sum = 0.0;
            for (DoubleWritable dw : vals)
                sum += dw.get();

            int i = key.i;
            int j = key.j;
            out.set(i + "," + j + "," + stripNegZero(sum));
            ctx.write(out, NullWritable.get());
        }

        private static String stripNegZero(double x) {
            return (x == 0.0) ? "0.0" : Double.toString(x);
        }
    }

    public static class CombineSum extends Reducer<Pair, DoubleWritable, Pair, DoubleWritable> {
        private final DoubleWritable outVal = new DoubleWritable();

        @Override
        protected void reduce(Pair key, Iterable<DoubleWritable> vals, Context ctx)
                throws IOException, InterruptedException {
            double sum = 0.0;
            for (DoubleWritable dw : vals)
                sum += dw.get();
            outVal.set(sum);
            ctx.write(key, outVal);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 4) {
            System.err.println("Usage: Multiply <M-path> <N-path> <intermediate-dir> <output-dir>");
            System.exit(2);
        }
        String mPath = args[0];
        String nPath = args[1];
        Path intermediate = new Path(args[2]);
        Path output = new Path(args[3]);

        Configuration conf = new Configuration();

        // Job 1 (partial products)
        Job job1 = Job.getInstance(conf, "MatMult-Join-PartialProducts");
        job1.setJarByClass(Multiply.class);

        MultipleInputs.addInputPath(job1, new Path(mPath), TextInputFormat.class, MapM.class);
        MultipleInputs.addInputPath(job1, new Path(nPath), TextInputFormat.class, MapN.class);

        job1.setMapOutputKeyClass(IntWritable.class);
        job1.setMapOutputValueClass(Elem.class);

        job1.setReducerClass(ReduceJoinMultiply.class);
        job1.setOutputKeyClass(Pair.class);
        job1.setOutputValueClass(DoubleWritable.class);

        job1.setOutputFormatClass(TextOutputFormat.class);
        FileOutputFormat.setOutputPath(job1, intermediate);

        if (!job1.waitForCompletion(true)) {
            System.err.println("Job 1 failed");
            System.exit(1);
        }

        // Job 2 (sum by i,j)
        Job job2 = Job.getInstance(conf, "MatMult-Sum-By-Pair");
        job2.setJarByClass(Multiply.class);

        job2.setInputFormatClass(TextInputFormat.class);
        TextInputFormat.addInputPath(job2, intermediate);

        job2.setMapperClass(MapPass.class);
        job2.setMapOutputKeyClass(Pair.class);
        job2.setMapOutputValueClass(DoubleWritable.class);

        // Use a combiner
        job2.setCombinerClass(CombineSum.class);

        job2.setReducerClass(ReduceSum.class);
        job2.setOutputKeyClass(Text.class); // final line "i j sum"
        job2.setOutputValueClass(NullWritable.class);

        job2.setOutputFormatClass(TextOutputFormat.class);
        FileOutputFormat.setOutputPath(job2, output);

        System.exit(job2.waitForCompletion(true) ? 0 : 1);
    }
}
