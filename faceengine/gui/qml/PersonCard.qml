import QtQuick
import QtQuick.Effects
import "."

Item {
    id: c
    property string name
    property int avatar: 0
    property color tint: Theme.accent
    property real strength: -1
    property string line1
    property string line2
    property bool showName: true
    default property alias extra: extraCol.data
    signal clicked()

    readonly property bool hovered: ma.containsMouse

    RectangularShadow {
        anchors.fill: bg
        radius: bg.radius
        blur: c.hovered ? 22 : 8
        offset.y: c.hovered ? 6 : 1
        color: Theme.dark ? "#70000000" : (c.hovered ? "#24000000" : "#12000000")
        Behavior on blur { NumberAnimation { duration: Theme.normal } }
        Behavior on offset.y { NumberAnimation { duration: Theme.normal } }
        scale: bg.scale
    }
    Rectangle {
        id: bg
        anchors.fill: parent
        radius: 14
        color: Theme.card
        border.width: Theme.dark ? 0.5 : 0
        border.color: Theme.hairline
        scale: c.hovered ? 1.025 : 1
        Behavior on scale { NumberAnimation { duration: Theme.normal; easing.type: Easing.OutCubic } }

        Column {
            anchors.centerIn: parent
            spacing: 10
            width: parent.width - 24
            Avatar {
                anchors.horizontalCenter: parent.horizontalCenter
                size: 104
                tid: c.avatar
                name: c.name
                tint: c.tint
                ring: c.strength
                ringColor: c.strength >= 0.85 ? Theme.green : c.tint
            }
            Text {
                visible: c.showName
                width: parent.width
                horizontalAlignment: Text.AlignHCenter
                elide: Text.ElideRight
                text: c.name
                font.family: Theme.font; font.pixelSize: 14; font.weight: Font.DemiBold
                color: Theme.text
            }
            Column {
                width: parent.width
                spacing: 1
                Text {
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
                    text: c.line1
                    font.family: Theme.font; font.pixelSize: 12
                    color: Theme.secondary
                }
                Text {
                    width: parent.width
                    horizontalAlignment: Text.AlignHCenter
                    visible: c.line2 !== ""
                    text: c.line2
                    font.family: Theme.font; font.pixelSize: 11
                    color: Theme.tertiary
                }
            }
            Column { id: extraCol; width: parent.width; spacing: 6 }
        }
    }
    MouseArea {
        id: ma
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: c.clicked()
        z: -1
    }
}
