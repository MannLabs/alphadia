/// `a < b` of numba, with NaN after all numbers.
#[inline]
fn numba_lt(a: f32, b: f32) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

/// The indices that sort `values`, as `np.argsort` in numba with its default quicksort. The order of equal
/// values is that of numba.
pub(crate) fn numba_argsort(values: &[f32], order: &mut Vec<usize>) {
    const SMALL: isize = 15;
    order.clear();
    order.extend(0..values.len());
    if values.len() < 2 {
        return;
    }
    let get = |order: &[usize], i: isize| values[order[i as usize]];
    let mut stack: Vec<(isize, isize)> = vec![(0, values.len() as isize - 1)];
    while let Some((mut low, mut high)) = stack.pop() {
        while high - low >= SMALL {
            // partition around the median of three
            let mid = (low + high) >> 1;
            if numba_lt(get(order, mid), get(order, low)) {
                order.swap(low as usize, mid as usize);
            }
            if numba_lt(get(order, high), get(order, mid)) {
                order.swap(high as usize, mid as usize);
            }
            if numba_lt(get(order, mid), get(order, low)) {
                order.swap(low as usize, mid as usize);
            }
            let pivot = get(order, mid);
            order.swap(high as usize, mid as usize);
            let (mut i, mut j) = (low, high - 1);
            loop {
                while i < high && numba_lt(get(order, i), pivot) {
                    i += 1;
                }
                while j >= low && numba_lt(pivot, get(order, j)) {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                order.swap(i as usize, j as usize);
                i += 1;
                j -= 1;
            }
            order.swap(i as usize, high as usize);
            if high - i > i - low {
                if high > i {
                    stack.push((i + 1, high));
                }
                high = i - 1;
            } else {
                if i > low {
                    stack.push((low, i - 1));
                }
                low = i + 1;
            }
        }
        // insertion sort of low..=high
        if high > low {
            for i in low + 1..=high {
                let k = order[i as usize];
                let value = values[k];
                let mut j = i;
                while j > low && numba_lt(value, get(order, j - 1)) {
                    order[j as usize] = order[j as usize - 1];
                    j -= 1;
                }
                order[j as usize] = k;
            }
        }
    }
}
