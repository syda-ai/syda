/** A plain reason for a failed request, from its HTTP status, for the end of a message:
 * "Could not load runs. You're signed out; sign in again." Status codes stay out of sight. */
export function statusHint(status: number): string {
  if (status === 401) return "You're signed out; sign in again.";
  if (status === 403) return "Your account can't do this.";
  if (status === 404) return "It no longer exists; it may have been deleted.";
  if (status === 409) return "It changed in the meantime; reload the page and try again.";
  if (status === 413) return "It's too large.";
  if (status === 422 || status === 400) return "Some of the values weren't accepted; check them and try again.";
  if (status === 429) return "Too many requests at once; wait a minute and try again.";
  if (status === 502 || status === 503 || status === 504) return "Syda is busy or restarting; try again in a moment.";
  if (status >= 500) return "Syda had a problem on its side; try again in a moment.";
  return "Try again in a moment.";
}
