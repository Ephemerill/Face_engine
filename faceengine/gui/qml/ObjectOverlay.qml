import QtQuick
import "."

// Detected objects (svc.sceneObjects, display-normalised boxes): thin boxes with a name pill. Read-only on Live;
// with `interactive` each box can be clicked ("Track more like this" on the Objects page).
Item {
    id: oo
    property var model
    property bool interactive: false
    property bool showConf: false
    signal picked(var obj)

    // the topmost detection containing the normalised point (nx, ny), as a plain object, or null
    function hit(nx, ny) {
        var best = null, area = 2
        for (var i = 0; i < rep.count; i++) {
            var it = rep.itemAt(i)
            if (!it) continue
            var d = it.d
            if (nx >= d.x1 && nx <= d.x2 && ny >= d.y1 && ny <= d.y2) {
                var a = (d.x2 - d.x1) * (d.y2 - d.y1)
                if (a < area) { area = a; best = d }        // the smallest box wins (a cup on a table)
            }
        }
        return best
    }

    Repeater {
        id: rep
        model: oo.model
        delegate: Item {
            id: ob
            readonly property var d: ({ name: model.name, kind: model.kind, entryId: model.entryId,
                                        x1: model.x1, y1: model.y1, x2: model.x2, y2: model.y2 })
            x: model.x1 * oo.width
            y: model.y1 * oo.height
            width: Math.max(2, (model.x2 - model.x1) * oo.width)
            height: Math.max(2, (model.y2 - model.y1) * oo.height)
            readonly property color tint: model.color
            Behavior on x { NumberAnimation { duration: 260; easing.type: Easing.OutCubic } }
            Behavior on y { NumberAnimation { duration: 260; easing.type: Easing.OutCubic } }
            Rectangle {
                anchors.fill: parent
                radius: 4
                color: hitMa.containsMouse ? Qt.rgba(ob.tint.r, ob.tint.g, ob.tint.b, 0.16) : "transparent"
                border.width: hitMa.containsMouse ? 2 : 1.25
                border.color: Qt.rgba(ob.tint.r, ob.tint.g, ob.tint.b, 0.9)
            }
            Rectangle {
                id: pill
                x: 0
                y: ob.y > height + 2 ? -height - 2 : 2
                width: Math.min(Math.max(ob.width, 30), lbl.implicitWidth + 12)
                height: 18
                radius: 5
                color: Qt.rgba(ob.tint.r, ob.tint.g, ob.tint.b, 0.88)
                Text {
                    id: lbl
                    anchors.left: parent.left
                    anchors.leftMargin: 6
                    anchors.right: parent.right
                    anchors.rightMargin: 6
                    anchors.verticalCenter: parent.verticalCenter
                    elide: Text.ElideRight
                    text: model.name + (oo.showConf ? "  " + Math.round(model.conf * 100) + "%" : "")
                    color: "#0B0B0C"
                    font.family: Theme.font; font.pixelSize: 11; font.weight: Font.DemiBold
                }
            }
            MouseArea {
                id: hitMa
                anchors.fill: parent
                enabled: oo.interactive
                hoverEnabled: oo.interactive
                cursorShape: oo.interactive ? Qt.PointingHandCursor : Qt.ArrowCursor
                onClicked: oo.picked(ob.d)
            }
        }
    }
}
