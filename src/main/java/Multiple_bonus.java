import java.io.*;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.MultipleInputs;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;

public class Multiple_bonus {

		public static class Elem implements Writable {
		public short tag; // 0 for M, 1 for N
		public int index; // one of the indexes (the other is used as a key)
		public double value;
		public Elem() {}
		public Elem(short tag, int index, double value) { this.tag = tag; this.index = index; this.value = value; }
		@Override public void write(DataOutput out) throws IOException { out.writeShort(tag); out.writeInt(index); out.writeDouble(value); }
		@Override public void readFields(DataInput in) throws IOException { tag = in.readShort(); index = in.readInt(); value = in.readDouble(); }
	}

	public static class Pair implements WritableComparable<Pair> {
		public int i;
		public int j;
		public Pair() {}
		public Pair(int i, int j) { this.i = i; this.j = j; }
		@Override public void write(DataOutput out) throws IOException { out.writeInt(i); out.writeInt(j); }
		@Override public void readFields(DataInput in) throws IOException { i = in.readInt(); j = in.readInt(); }
		@Override public int compareTo(Pair o) { int c = Integer.compare(this.i, o.i); return (c != 0) ? c : Integer.compare(this.j, o.j); }
		@Override public boolean equals(Object o) { if (!(o instanceof Pair)) return false; Pair p = (Pair)o; return i==p.i && j==p.j; }
		@Override public int hashCode() { return 31*i + j; }
		@Override public String toString() { return i + "," + j; }
	}

	// Mapper for M
	public static class MapM extends Mapper<LongWritable, Text, Pair, Elem> {
		private final Pair outKey = new Pair();
		private final Elem outVal = new Elem((short)0,0,0.0);
		private int baseK, Nc;
		@Override protected void setup(Context ctx) {
			Configuration c = ctx.getConfiguration(); baseK = c.getInt("matmult.baseK", 0); Nc = c.getInt("matmult.Nc", 0);
		}
		@Override protected void map(LongWritable k, Text v, Context ctx) throws IOException, InterruptedException {
			String line = v.toString().trim(); if (line.isEmpty() || line.startsWith("#")) return;
			String[] parts = line.split("[,\\s]+"); if (parts.length < 3) return;
			int i = Integer.parseInt(parts[0]); int j = Integer.parseInt(parts[1]); double val = Double.parseDouble(parts[2]);
			outVal.tag = 0; outVal.index = j; outVal.value = val;
			for (int kIdx = baseK; kIdx < baseK + Nc; kIdx++) { outKey.i = i; outKey.j = kIdx; ctx.write(outKey, outVal); }
		}
	}

	// Mapper for N
	public static class MapN extends Mapper<LongWritable, Text, Pair, Elem> {
		private final Pair outKey = new Pair();
		private final Elem outVal = new Elem((short)1,0,0.0);
		private int baseI, Mr;
		@Override protected void setup(Context ctx) { Configuration c = ctx.getConfiguration(); baseI = c.getInt("matmult.baseI", 0); Mr = c.getInt("matmult.Mr", 0); }
		@Override protected void map(LongWritable k, Text v, Context ctx) throws IOException, InterruptedException {
			String line = v.toString().trim(); if (line.isEmpty() || line.startsWith("#")) return;
			String[] parts = line.split("[,\\s]+"); if (parts.length < 3) return;
			int j = Integer.parseInt(parts[0]); int kk = Integer.parseInt(parts[1]); double val = Double.parseDouble(parts[2]);
			outVal.tag = 1; outVal.index = j; outVal.value = val;
			for (int ii = baseI; ii < baseI + Mr; ii++) { outKey.i = ii; outKey.j = kk; ctx.write(outKey, outVal); }
		}
	}

	// Reducer: aggregate M and N values by j and compute dot product
	public static class Reduce extends Reducer<Pair, Elem, Text, NullWritable> {
		private final Text out = new Text();
		@Override protected void reduce(Pair key, Iterable<Elem> vals, Context ctx) throws IOException, InterruptedException {
			Map<Integer, Double> m = new HashMap<>(); Map<Integer, Double> n = new HashMap<>();
			for (Elem e : vals) {
				int j = e.index; if (e.tag == 0) m.merge(j, e.value, Double::sum); else n.merge(j, e.value, Double::sum);
			}

			double sum = 0.0;
			if (m.size() < n.size()) {
				for (Map.Entry<Integer, Double> me : m.entrySet()) { Double nv = n.get(me.getKey()); if (nv != null) sum += me.getValue()*nv; }
			} else {
				for (Map.Entry<Integer, Double> ne : n.entrySet()) { Double mv = m.get(ne.getKey()); if (mv != null) sum += mv*ne.getValue(); }
			}
			out.set(key.i + "," + key.j + "," + stripNegZero(sum)); ctx.write(out, NullWritable.get());
		}
		private static String stripNegZero(double x) { return (x == 0.0) ? "0.0" : Double.toString(x); }
	}

	public static void main(String[] args) throws Exception {
		// How to compile and run:
		// hadoop jar Multiple_bonus.jar Multiple_bonus <M> <N> <Mr> <Nc> <output-dir>
		if (args.length != 5) {
			System.err.println("Usage: Multiple_bonus <M> <N> <Mr> <Nc> <output-dir>");
			System.exit(2);
		}
		
		String mPath = args[0], nPath = args[1]; String outDir = args[4];
		int Mr = Integer.parseInt(args[2]); int Nc = Integer.parseInt(args[3]);
		int baseI = 0, baseK = 0; 

		Configuration conf = new Configuration();
		conf.setInt("matmult.baseI", baseI);
		conf.setInt("matmult.baseK", baseK);
		conf.setInt("matmult.Mr", Mr);
		conf.setInt("matmult.Nc", Nc);

		Job job = Job.getInstance(conf, "MatMult-OneJob"); job.setJarByClass(Multiple_bonus.class);

		MultipleInputs.addInputPath(job, new Path(mPath), TextInputFormat.class, MapM.class);
		MultipleInputs.addInputPath(job, new Path(nPath), TextInputFormat.class, MapN.class);

		job.setMapOutputKeyClass(Pair.class); job.setMapOutputValueClass(Elem.class);
		job.setReducerClass(Reduce.class);
		job.setOutputKeyClass(Text.class); job.setOutputValueClass(NullWritable.class);
		job.setOutputFormatClass(TextOutputFormat.class);
		FileOutputFormat.setOutputPath(job, new Path(outDir));

		System.exit(job.waitForCompletion(true) ? 0 : 1);
	}
}

