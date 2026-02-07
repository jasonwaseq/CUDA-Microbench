#!/usr/bin/env bash
LOG=$1

if [ -z "$LOG" ]; then
  echo "Usage: $0 <tegrastats.log>"
  exit 1
fi

awk '
{
  for (i=1; i<=NF; i++) {
    if ($i == "VDD_IN") {
      split($(i+1), a, "mW")
      sum += a[1]
      cnt++
    }
  }
}
END {
  if (cnt > 0)
    printf("Avg VDD_IN: %.1f mW (%.2f W)\n", sum/cnt, (sum/cnt)/1000.0)
  else
    print "No VDD_IN samples found"
}' "$LOG"
