/* Money flowchart. Width grows with the square root of the amount, so small days stay visible. */
function flowScale(value, largest) {
  const ratio = largest > 0 ? Math.sqrt(Math.min(Math.abs(value) / largest, 1)) : 0;
  return { width: value ? 3 + 37 * ratio : 0, seconds: 4.5 - 3 * ratio, out: value < 0 };
}
if (typeof module !== 'undefined') module.exports = { flowScale };
