import QtQuick
import QtQuick.Shapes
import "."

// Editable outline of one place on the frozen still (display-normalised points). Dragging edits a local copy;
// the change is committed (pointsEdited / lineEdited) on release only, never per move.
//   vertex handles: 12 px dots with 24 px hit targets; right-click a vertex deletes it (at least 3 stay)
//   edge midpoints: a "+" inserts a vertex;  door / tripwire: 2 endpoint handles + a "flip inside" button
Item {
    id: ed
    property string key
    property string label
    property var pts: []
    property var line: []
    property string inside: "left"
    property color tint: Theme.accent
    property bool dashed: false
    property bool selected: false
    property bool editable: true
    signal pointsEdited(var pts)
    signal lineEdited(var pts)
    signal flipRequested()
    signal clicked()
    z: selected ? 8 : 7

    property var work: []
    property var lwork: []
    property bool dragging: false
    property bool moved: false
    function copy(a) {
        var out = []
        if (!a) return out
        for (var i = 0; i < a.length; i++) out.push([a[i][0], a[i][1]])
        return out
    }
    onPtsChanged: if (!dragging) work = copy(pts)
    onLineChanged: if (!dragging) lwork = copy(line)
    Component.onCompleted: { work = copy(pts); lwork = copy(line) }

    function px(p) { return Qt.point(p[0] * width, p[1] * height) }
    function ring(a) {
        var out = []
        if (!a || a.length < 2) return out
        for (var i = 0; i < a.length; i++) out.push(px(a[i]))
        out.push(px(a[0]))
        return out
    }
    function norm(item, mx, my) {
        var p = item.mapToItem(ed, mx, my)
        return [Math.max(-0.05, Math.min(1.05, p.x / Math.max(1, width))),
                Math.max(-0.05, Math.min(1.05, p.y / Math.max(1, height)))]
    }
    function centre() {
        var a = work.length >= 3 ? work : lwork
        if (!a || a.length === 0) return Qt.point(-1000, -1000)
        var x = 0, y = 0
        for (var i = 0; i < a.length; i++) { x += a[i][0]; y += a[i][1] }
        return Qt.point(x / a.length * width, y / a.length * height)
    }
    function chevron() {
        if (lwork.length !== 2) return []
        var x0 = lwork[0][0] * width, y0 = lwork[0][1] * height, x1 = lwork[1][0] * width, y1 = lwork[1][1] * height
        var dx = x1 - x0, dy = y1 - y0, n = Math.sqrt(dx * dx + dy * dy)
        if (n < 1) return []
        dx /= n; dy /= n
        var nx = inside === "left" ? dy : -dy, ny = inside === "left" ? -dx : dx
        var mx = (x0 + x1) / 2, my = (y0 + y1) / 2, s = 6
        return [Qt.point(mx - dx * s + nx * 3, my - dy * s + ny * 3), Qt.point(mx + nx * (s + 4), my + ny * (s + 4)),
                Qt.point(mx + dx * s + nx * 3, my + dy * s + ny * 3)]
    }
    readonly property point flipPos: {
        if (lwork.length !== 2) return Qt.point(-1000, -1000)
        var x0 = lwork[0][0] * width, y0 = lwork[0][1] * height, x1 = lwork[1][0] * width, y1 = lwork[1][1] * height
        var dx = x1 - x0, dy = y1 - y0, n = Math.max(1, Math.sqrt(dx * dx + dy * dy))
        var nx = inside === "left" ? dy / n : -dy / n, ny = inside === "left" ? -dx / n : dx / n
        return Qt.point((x0 + x1) / 2 - nx * 20, (y0 + y1) / 2 - ny * 20)
    }

    // ---------------------------------------------------------------- outline
    Shape {
        id: fillShape
        anchors.fill: parent
        visible: ed.work.length >= 3
        containsMode: Shape.FillContains
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: ed.tint
            strokeWidth: ed.selected ? 2 : 1.5
            strokeStyle: ed.dashed ? ShapePath.DashLine : ShapePath.SolidLine
            dashPattern: [4, 3]
            fillColor: Qt.rgba(ed.tint.r, ed.tint.g, ed.tint.b, ed.selected ? 0.18 : 0.10)
            joinStyle: ShapePath.RoundJoin
            PathPolyline { path: ed.ring(ed.work) }
        }
    }
    MouseArea {      // select by clicking inside the outline (the rest of the picture stays clickable below)
        anchors.fill: parent
        containmentMask: fillShape
        enabled: ed.work.length >= 3
        cursorShape: Qt.PointingHandCursor
        onClicked: ed.clicked()
    }
    Shape {
        anchors.fill: parent
        visible: ed.lwork.length === 2
        preferredRendererType: Shape.CurveRenderer
        ShapePath {
            strokeColor: ed.tint
            strokeWidth: 2.5
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            strokeStyle: ed.dashed ? ShapePath.DashLine : ShapePath.SolidLine
            dashPattern: [3, 2]
            PathPolyline { path: ed.lwork.length === 2 ? [ed.px(ed.lwork[0]), ed.px(ed.lwork[1])] : [] }
        }
        ShapePath {
            strokeColor: ed.tint
            strokeWidth: 2
            fillColor: "transparent"
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            PathPolyline { path: ed.chevron() }
        }
    }
    // name pill
    Rectangle {
        readonly property point c: ed.centre()
        x: Math.round(c.x - width / 2)
        y: Math.round(c.y - height / 2)
        width: nm.implicitWidth + 14
        height: 20
        radius: 10
        color: ed.selected ? ed.tint : Qt.rgba(0.08, 0.08, 0.09, 0.66)
        border.width: 0.5
        border.color: Qt.rgba(ed.tint.r, ed.tint.g, ed.tint.b, 0.7)
        Text {
            id: nm
            anchors.centerIn: parent
            text: ed.label
            color: "white"
            font.family: Theme.font; font.pixelSize: 11; font.weight: Font.Medium
        }
        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: ed.clicked() }
    }

    // ---------------------------------------------------------------- edge midpoints: insert a vertex
    Repeater {
        model: ed.selected && ed.editable && ed.work.length >= 3 && ed.work.length < 32 ? ed.work.length : 0
        delegate: Item {
            readonly property var a: ed.work[index] || [0, 0]
            readonly property var b: ed.work[(index + 1) % ed.work.length] || [0, 0]
            x: (a[0] + b[0]) / 2 * ed.width - 12
            y: (a[1] + b[1]) / 2 * ed.height - 12
            width: 24; height: 24
            visible: Math.abs(a[0] - b[0]) * ed.width + Math.abs(a[1] - b[1]) * ed.height > 44
            Rectangle {
                anchors.centerIn: parent
                width: 14; height: 14; radius: 7
                color: plusMa.containsMouse ? ed.tint : Qt.rgba(1, 1, 1, 0.85)
                border.width: 1
                border.color: ed.tint
                Icon { anchors.centerIn: parent; name: "plus"; size: 10; stroke: 2.2
                       color: plusMa.containsMouse ? "white" : ed.tint }
            }
            MouseArea {
                id: plusMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: {
                    var w = ed.copy(ed.work)
                    w.splice(index + 1, 0, [(parent.a[0] + parent.b[0]) / 2, (parent.a[1] + parent.b[1]) / 2])
                    ed.work = w
                    ed.pointsEdited(w)
                }
            }
        }
    }

    // ---------------------------------------------------------------- vertex handles
    Repeater {
        model: ed.selected && ed.editable ? ed.work.length : 0
        delegate: Item {
            readonly property var p: ed.work[index] || [0, 0]
            x: p[0] * ed.width - 12
            y: p[1] * ed.height - 12
            width: 24; height: 24
            Rectangle {
                anchors.centerIn: parent
                width: 12; height: 12; radius: 6
                color: "white"
                border.width: 2
                border.color: ed.tint
                scale: vMa.pressed ? 1.25 : (vMa.containsMouse ? 1.12 : 1)
                Behavior on scale { NumberAnimation { duration: 90 } }
            }
            MouseArea {
                id: vMa
                anchors.fill: parent
                hoverEnabled: true
                acceptedButtons: Qt.LeftButton | Qt.RightButton
                cursorShape: Qt.SizeAllCursor
                preventStealing: true
                onPressed: (m) => { if (m.button === Qt.LeftButton) { ed.dragging = true; ed.moved = false } }
                onPositionChanged: (m) => {
                    if (!ed.dragging) return
                    var w = ed.copy(ed.work)
                    w[index] = ed.norm(vMa, m.x, m.y)
                    ed.work = w
                    ed.moved = true
                }
                onReleased: (m) => {
                    if (m.button !== Qt.LeftButton || !ed.dragging) return
                    ed.dragging = false
                    if (ed.moved) ed.pointsEdited(ed.copy(ed.work))
                }
                onCanceled: { ed.dragging = false; ed.work = ed.copy(ed.pts) }
                onClicked: (m) => {
                    if (m.button === Qt.RightButton && ed.work.length > 3) {
                        var w = ed.copy(ed.work)
                        w.splice(index, 1)
                        ed.work = w
                        ed.pointsEdited(w)
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- door / tripwire endpoints + flip
    Repeater {
        model: ed.selected && ed.editable ? ed.lwork.length : 0
        delegate: Item {
            readonly property var p: ed.lwork[index] || [0, 0]
            x: p[0] * ed.width - 12
            y: p[1] * ed.height - 12
            width: 24; height: 24
            Rectangle {
                anchors.centerIn: parent
                width: 12; height: 12; radius: 3
                rotation: 45
                color: ed.tint
                border.width: 2
                border.color: "white"
            }
            MouseArea {
                id: lMa
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.SizeAllCursor
                preventStealing: true
                onPressed: { ed.dragging = true; ed.moved = false }
                onPositionChanged: (m) => {
                    if (!ed.dragging) return
                    var w = ed.copy(ed.lwork)
                    w[index] = ed.norm(lMa, m.x, m.y)
                    ed.lwork = w
                    ed.moved = true
                }
                onReleased: {
                    if (!ed.dragging) return
                    ed.dragging = false
                    if (ed.moved) ed.lineEdited(ed.copy(ed.lwork))
                }
                onCanceled: { ed.dragging = false; ed.lwork = ed.copy(ed.line) }
            }
        }
    }
    Rectangle {
        visible: ed.selected && ed.editable && ed.lwork.length === 2
        x: ed.flipPos.x - width / 2
        y: ed.flipPos.y - height / 2
        width: 24; height: 24; radius: 12
        color: flipMa.containsMouse ? ed.tint : Qt.rgba(0.08, 0.08, 0.09, 0.72)
        border.width: 1
        border.color: ed.tint
        Icon { anchors.centerIn: parent; name: "flip"; size: 14; stroke: 1.9; color: "white"; rotation: 90 }
        MouseArea {
            id: flipMa
            anchors.fill: parent
            hoverEnabled: true
            cursorShape: Qt.PointingHandCursor
            onClicked: ed.flipRequested()
        }
    }
}
