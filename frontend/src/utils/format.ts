export function formatSeconds(seconds: number): string {
  const whole = Math.floor(seconds);
  return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

export const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? "" : "s"}`;

/** Where a chunk is in its document: a time for audio, otherwise a page. Stored pages start at 0. */
export function locationLabel(chunk: { page_number: number; start_time: number | null }): string {
  if (chunk.start_time === null) return `page ${chunk.page_number + 1}`;
  const seconds = Math.floor(chunk.start_time);
  return `at ${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}
