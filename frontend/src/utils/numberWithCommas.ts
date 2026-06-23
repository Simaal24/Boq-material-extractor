export default function numberWithCommas(x: number | string): string {
  if (x == null) return '0';
  return x.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}
