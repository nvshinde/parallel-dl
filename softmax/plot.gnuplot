set terminal pdfcairo size 5in,4in enhanced font 'Helvetica,12'
set output "plot.pdf"

set datafile separator ","
set title "Input vs Execution time"
set xlabel "Input size(2^x)"
set ylabel "Time (s)"
set key left top
set grid

set logscale y

plot "exec_time.dat" using 1:2 with linespoints title "CPU", \
    "exec_time.dat" using 1:3 with linespoints title "CPU-Numpy", \
    "exec_time.dat" using 1:5 with linespoints title "CUDA-naive", \
    "exec_time.dat" using 1:6 with linespoints title "CUDA-reduction", \
    "exec_time.dat" using 1:7 with linespoints title "CUDA-loop-unrolled", \
    "exec_time.dat" using 1:4 with linespoints title "pyTorch"

