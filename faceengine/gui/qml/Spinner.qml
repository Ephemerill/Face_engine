import QtQuick
import QtQuick.Shapes
import "."

Shape {
    id: sp
    property color color: Theme.secondary
    property real lineWidth: 2
    width: 18; height: 18
    preferredRendererType: Shape.CurveRenderer
    RotationAnimator on rotation { from: 0; to: 360; duration: 900; loops: Animation.Infinite; running: sp.visible }
    ShapePath {
        strokeColor: sp.color
        strokeWidth: sp.lineWidth
        fillColor: "transparent"
        capStyle: ShapePath.RoundCap
        PathAngleArc {
            centerX: sp.width / 2; centerY: sp.height / 2
            radiusX: sp.width / 2 - sp.lineWidth; radiusY: sp.height / 2 - sp.lineWidth
            startAngle: 0; sweepAngle: 270
        }
    }
}
