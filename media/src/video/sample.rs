use super::VideoFrame;
use crate::{Error, RationalTime, error};

/// Select the frame visible at each requested time, in request order.
///
/// The input must be in presentation order. This makes one forward pass,
/// reading at most one frame past the last request. Repeated selections
/// share pixel storage. For distant requests, seek the reader first.
pub fn sample_frames(
    frames: impl IntoIterator<Item = Result<VideoFrame, Error>>,
    times: &[RationalTime],
) -> Result<Vec<VideoFrame>, Error> {
    if times.is_empty() {
        return Ok(Vec::new());
    }
    let mut requests: Vec<_> = times.iter().copied().enumerate().collect();
    requests.sort_unstable_by_key(|&(_, time)| time);

    let mut frames = frames.into_iter().peekable();
    let mut active = frames.next().transpose()?.ok_or(error::OUT_OF_RANGE)?;
    let mut output = Vec::with_capacity(times.len());
    for (index, time) in requests {
        if time < active.timestamp {
            return Err(error::OUT_OF_RANGE);
        }
        while active.timestamp < time {
            match frames.peek() {
                Some(Ok(next)) if next.timestamp > time => break,
                Some(_) => {
                    let next = frames.next().expect("peek found the next frame")?;
                    if next.timestamp < active.timestamp {
                        return Err(error::invalid_input("frames out of presentation order"));
                    }
                    active = next;
                }
                None => {
                    let duration = active.duration.ok_or(error::OUT_OF_RANGE)?;
                    if time
                        >= active
                            .timestamp
                            .checked_add(duration)
                            .ok_or(error::OUT_OF_RANGE)?
                    {
                        return Err(error::OUT_OF_RANGE);
                    }
                    break;
                }
            }
        }
        output.push((index, active.try_clone()?));
    }
    output.sort_unstable_by_key(|(index, _)| *index);
    Ok(output.into_iter().map(|(_, frame)| frame).collect())
}
