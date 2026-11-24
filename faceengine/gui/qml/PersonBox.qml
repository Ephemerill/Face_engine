import QtQuick
import QtQuick.Effects
import "."

// One tracked person over the video. Geometry eases toward each new detection, so motion is smooth
// even though detections arrive at camera rate; appears/disappears with a fade.
Item {
    id: box
    property var m                       // model row (roles)
    property Item area                   // overlay item (video content rect)
    property bool selected: false
    signal picked()

    property bool ready: false
    Component.onCompleted: Qt.callLater(function () { box.ready = true })

    x: m.bx * area.width
    y: m.by * area.height
    width: Math.max(8, m.bw * area.width)
    height: Math.max(8, m.bh * area.height)
    Behavior on x { enabled: box.ready; NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
    Behavior on y { enabled: box.ready; NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
    Behavior on width { enabled: box.ready; NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }
    Behavior on height { enabled: box.ready; NumberAnimation { duration: 120; easing.type: Easing.OutCubic } }

    opacity: m.alive ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: 260; easing.type: Easing.OutQuad } }

    readonly property color tone: m.known ? m.color : "#FFFFFF"

    // Label placement: above the face when there is one (faces don't overlap the way bodies do in a hug),
    // otherwise at the top-left of the body box. `labelShift` is set by the page's collision pass.
    property real labelShift: 0
    readonly property real pillW: pill.width
    readonly property real pillH: pill.height
    readonly property real pillX: pill.x
    readonly property bool pillShown: pill.visible
    readonly property real pillBaseX: m.faceSeen ? (m.fx - m.bx) * area.width + m.fw * area.width / 2 - pill.width / 2 : 0
    readonly property real pillBaseY: m.faceSeen
        ? ((m.fy * area.height > pill.height + 10) ? (m.fy - m.by) * area.height - pill.height - 8
                                                    : (m.fy - m.by + m.fh) * area.height + 8)
        : (box.y > pill.height + 8 ? -pill.height - 7 : 7)
    Behavior on labelShift { NumberAnimation { duration: 180; easing.type: Easing.OutCubic } }

    Rectangle {
        anchors.fill: parent
        radius: 12
        color: box.selected ? Qt.rgba(box.tone.r, box.tone.g, box.tone.b, 0.10) : "transparent"
        // bodies in contact overlap heavily: draw them lighter so the faces and names stay readable
        border.width: box.selected ? 3 : (m.contact ? 1 : (m.known ? 2 : 1.5))
        border.color: m.known ? Qt.rgba(box.tone.r, box.tone.g, box.tone.b, m.contact ? 0.55 : 1.0)
                              : Qt.rgba(1, 1, 1, m.contact ? 0.4 : 0.65)
        Behavior on border.color { ColorAnimation { duration: 300 } }
        Behavior on color { ColorAnimation { duration: 200 } }
    }
    Rectangle {   // face box
        visible: m.hasFace && m.kind === "person"
        border.width: m.contact ? 2 : 1
        border.color: m.contact && m.known && m.faceSeen ? box.tone : Qt.rgba(1, 1, 1, 0.55)
        x: (m.fx - m.bx) * box.area.width
        y: (m.fy - m.by) * box.area.height
        width: m.fw * box.area.width
        height: m.fh * box.area.height
        radius: 8
        color: "transparent"
    }

    // label pill (above the box when there's room)
    Rectangle {
        id: pill
        visible: m.label !== ""
        x: Math.max(-box.x + 4, Math.min(box.area.width - box.x - width - 4, box.pillBaseX))
        y: box.pillBaseY - box.labelShift
        Behavior on x { enabled: box.ready; NumberAnimation { duration: 140; easing.type: Easing.OutCubic } }
        Behavior on y { enabled: box.ready; NumberAnimation { duration: 140; easing.type: Easing.OutCubic } }
        height: 34
        width: row.implicitWidth + 18
        radius: 17
        color: Qt.rgba(0.08, 0.08, 0.09, 0.72)
        border.width: 0.5
        border.color: Qt.rgba(1, 1, 1, 0.18)
        scale: box.ready ? 1 : 0.85
        Behavior on scale { NumberAnimation { duration: 220; easing.type: Easing.OutBack } }
        Row {
            id: row
            anchors.verticalCenter: parent.verticalCenter
            x: 6
            spacing: 8
            Avatar {
                visible: m.known && m.avatar > 0
                tid: m.avatar
                name: m.label
                tint: box.tone
                size: 24
                anchors.verticalCenter: parent.verticalCenter
            }
            Rectangle {
                visible: !(m.known && m.avatar > 0)
                width: 10; height: 10; radius: 5
                color: m.known ? box.tone : "#C7C7CC"
                anchors.verticalCenter: parent.verticalCenter
            }
            Column {
                anchors.verticalCenter: parent.verticalCenter
                spacing: 0
                Text {
                    text: m.label
                    font.family: Theme.font
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                    color: "white"
                }
                Text {
                    text: m.sub
                    font.family: Theme.font
                    font.pixelSize: 11
                    color: Qt.rgba(1, 1, 1, 0.68)
                }
            }
        }
    }
    MouseArea {
        anchors.fill: parent
        cursorShape: Qt.PointingHandCursor
        onClicked: box.picked()
    }
}
