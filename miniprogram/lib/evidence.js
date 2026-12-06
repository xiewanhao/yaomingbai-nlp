const titles = { DOSE:'单次剂量', FREQ:'频次', ROUTE:'给药途径', DURATION:'疗程', INDICATION:'适应症状', SPECIAL:'特殊人群', CONTRA:'说明书禁忌', RESTRICTION:'用药限制', NOTE:'注意事项' };
function evidence(result, lines) {
  const chars = Array.from(result.text);
  return result.points.map((point, index) => {
    const hits = lines.filter(line => line.start < point.end && line.end > point.start);
    return {
      id:index, title:titles[point.label] || point.label, value:point.text, section:point.section || '',
      quote:hits.length ? hits.map(line => chars.slice(line.start,line.end).join('')).join('\n') : chars.slice(point.start,point.end).join(''),
      review:hits.some(line => line.review_text),
      boxes:hits.map((line, id) => {
        const [x,y,r,b] = line.box;
        return {id,style:'left:'+x*100+'%;top:'+y*100+'%;width:'+(r-x)*100+'%;height:'+(b-y)*100+'%'};
      })
    };
  });
}
module.exports = { evidence };
