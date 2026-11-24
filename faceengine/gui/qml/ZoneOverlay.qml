import QtQuick
import QtQuick.Shapes
import "."

// Places drawn over the picture (read-only, no mouse handling): a tinted outline per zone / piece of furniture,
// door thresholds and tripwires as a 2 px line with a chevron toward the inside, and a name pill at the centre.
// Points come display-normalised from svc.places (poly / line live; spoly / sline on the frozen still).
Item {
    id: zo
    property var model
    property bool still: false

    function px(p) { return Qt.point(p[0] * zo.width, p[1] * zo.height) }
    function ring(pts) {
        var out = []
        if (!pts || pts.length < 2) return out
        for (var i = 0; i < pts.length; i++) out.push(px(pts[i]))
        out.push(px(pts[0]))
        return out
    }
    function seg(l) { return (l && l.length === 2) ? [px(l[0]), px(l[1])] : [] }
    // chevron at the line's middle pointing to the `inside` side (left of p0 -> p1, y down: normal (dy, -dx))
    function chevron(l, inside) {
        if (!l || l.length !== 2) return []
        var x0 = l[0][0] * zo.width, y0 = l[0][1] * zo.height, x1 = l[1][0] * zo.width, y1 = l[1][1] * zo.height
        var dx = x1 - x0, dy = y1 - y0, n = Math.sqrt(dx * dx + dy * dy)
        if (n < 1) return []
        dx /= n; dy /= n
        var nx = inside === "left" ? dy : -dy, ny = inside === "left" ? -dx : dx
        var mx = (x0 + x1) / 2, my = (y0 + y1) / 2, s = 6
        return [Qt.point(mx - dx * s + nx * 3, my - dy * s + ny * 3), Qt.point(mx + nx * (s + 4), my + ny * (s + 4)),
                Qt.point(mx + dx * s + nx * 3, my + dy * s + ny * 3)]
    }
    function centre(pts, l) {
        var src = (pts && pts.length >= 3) ? pts : l
        if (!src || src.length === 0) return Qt.point(-1000, -1000)
        var x = 0, y = 0
        for (var i = 0; i < src.length; i++) { x += src[i][0]; y += src[i][1] }
        return Qt.point(x / src.length * zo.width, y / src.length * zo.height)
    }

    Repeater {
        model: zo.model
        delegate: Item {
            id: pl
            width: zo.width
            height: zo.height
            readonly property var pts: zo.still ? model.spoly : model.poly
            readonly property var ln: zo.still ? model.sline : model.line
            readonly property string side: zo.still ? model.sinside : model.inside
            readonly property color tint: model.color
            readonly property point c: zo.centre(pl.pts, pl.ln)

            Shape {
                anchors.fill: parent
                visible: pl.pts !== undefined && pl.pts.length >= 3
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: Qt.rgba(pl.tint.r, pl.tint.g, pl.tint.b, 0.85)
                    strokeWidth: 1.5
                    strokeStyle: model.needsReview ? ShapePath.DashLine : ShapePath.SolidLine
                    dashPattern: [4, 3]
                    fillColor: Qt.rgba(pl.tint.r, pl.tint.g, pl.tint.b, 0.10)
                    joinStyle: ShapePath.RoundJoin
                    PathPolyline { path: zo.ring(pl.pts) }
                }
            }
            Shape {
                anchors.fill: parent
                visible: pl.ln !== undefined && pl.ln.length === 2
                preferredRendererType: Shape.CurveRenderer
                ShapePath {
                    strokeColor: pl.tint
                    strokeWidth: 2
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    PathPolyline { path: zo.seg(pl.ln) }
                }
                ShapePath {
                    strokeColor: pl.tint
                    strokeWidth: 2
                    fillColor: "transparent"
                    capStyle: ShapePath.RoundCap
                    joinStyle: ShapePath.RoundJoin
                    PathPolyline { path: zo.chevron(pl.ln, pl.side) }
                }
            }
            Rectangle {
                x: Math.round(pl.c.x - width / 2)
                y: Math.round(pl.c.y - height / 2)
                width: nm.implicitWidth + 14
                height: 20
                radius: 10
                color: Qt.rgba(0.08, 0.08, 0.09, 0.62)
                border.width: 0.5
                border.color: Qt.rgba(pl.tint.r, pl.tint.g, pl.tint.b, 0.7)
                Text {
                    id: nm
                    anchors.centerIn: parent
                    text: model.name
                    color: "white"
                    font.family: Theme.font; font.pixelSize: 11; font.weight: Font.Medium
                }
            }
        }
    }
}
