# Display pool truth: corrections

Truth of the pool photographs (`display_pool_folds.json` lists them) is each photograph's own: the datasets' digit boxes where a dataset
shipped them, and boxes marked by eye on the real evaluation slices. A box is corrected in the pool's truth file only when a fold misses a
readout and the label is plainly wrong, and every change is listed here (photograph, old, new, why).

| photograph | old | new | why |
|---|---|---|---|
| none yet | | | Eight photographs with a missed readout (first fold: Commons scoreboard, caliper, thermometer on a table; Roboflow bench readouts) were looked at with their boxes drawn on the picture: every label matched its display, so none was changed. |
| none yet | | | Refiner round: twelve photographs the fold refiners find no matching line on (six water/electricity meter photographs, six price-label displays) were looked at with truth, window and found lines drawn. Every truth box lies on a readout; several are drawn loose or overlap a neighbour's box (box style of the dataset), which is why a tight found line misses IoU 0.5. No label was changed. |
