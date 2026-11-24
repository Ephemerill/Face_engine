import QtQuick
import QtQuick.Shapes

// Paints the outside of a rounded corner in `fill` so the item beneath appears rounded (no offscreen pass).
Shape {
    id: c
    property real size: 12
    property int corner: 0          // 0 TL, 1 TR, 2 BL, 3 BR
    property color fill: "white"
    width: size; height: size
    preferredRendererType: Shape.CurveRenderer
    rotation: [0, 90, 270, 180][corner]
    ShapePath {
        fillColor: c.fill
        strokeColor: "transparent"
        startX: 0; startY: 0
        PathLine { x: c.size; y: 0 }
        PathArc { x: 0; y: c.size; radiusX: c.size; radiusY: c.size; direction: PathArc.Counterclockwise }
        PathLine { x: 0; y: 0 }
    }
}
